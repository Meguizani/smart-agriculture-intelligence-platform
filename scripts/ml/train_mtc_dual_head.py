from pathlib import Path
import sys
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts" / "ml"))
sys.path.insert(0, str(ROOT / "scripts" / "ml" / "models"))

from datasets.mtc_density_dataset import MTCDensityDataset
from mtc_dual_head import MTCDualHeadCNN


# Configuration
SEED = 42
BATCH_SIZE = 2
TRAIN_SAMPLES = 400
VAL_SAMPLES = 1000
EPOCH_STEPS = TRAIN_SAMPLES // BATCH_SIZE
LEARNING_RATE = 5e-4
DENSITY_WEIGHT = 5.0
COUNT_WEIGHT = 1.0
NUM_THREADS = 4

DEVICE = torch.device("cpu")

OUTPUT_DIR = ROOT / "reports" / "mtc_dual_head"
CHECKPOINT_DIR = ROOT / "checkpoints" / "mtc_uav" / "dual_head"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(NUM_THREADS)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()

    targets_all = []
    predictions_all = []

    for images, densities, counts in loader:
        images = images.to(DEVICE)

        _, predicted_counts = model(images)

        targets_all.extend(counts.numpy().tolist())
        predictions_all.extend(predicted_counts.cpu().numpy().tolist())

    targets = np.asarray(targets_all, dtype=np.float64)
    predictions = np.asarray(predictions_all, dtype=np.float64)

    errors = predictions - targets

    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "bias": float(np.mean(errors)),
        "prediction_mean": float(predictions.mean()),
        "prediction_std": float(predictions.std()),
        "prediction_min": float(predictions.min()),
        "prediction_max": float(predictions.max()),
        "targets": targets,
        "predictions": predictions,
    }


def main():
    print("\n========== LOADING DATA ==========")

    train_dataset = MTCDensityDataset(split="train")
    val_dataset = MTCDensityDataset(split="val")

    if TRAIN_SAMPLES > len(train_dataset):
        raise ValueError("Not enough training samples.")

    if VAL_SAMPLES > len(val_dataset):
        raise ValueError("Not enough validation samples.")

    train_rng = np.random.default_rng(SEED + 1)
    val_rng = np.random.default_rng(SEED)

    train_indices = train_rng.choice(
        len(train_dataset), TRAIN_SAMPLES, replace=False
    ).tolist()

    val_indices = val_rng.choice(
        len(val_dataset), VAL_SAMPLES, replace=False
    ).tolist()

    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        drop_last=True,
    )

    val_loader = DataLoader(
        Subset(val_dataset, val_indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    print("Train patches:", len(train_dataset))
    print("Validation patches:", len(val_dataset))
    print("Training subset:", TRAIN_SAMPLES)
    print("Validation subset:", VAL_SAMPLES)

    set_seed(SEED)

    model = MTCDualHeadCNN(
        initial_count=float(train_dataset.manifest["point_count"].mean())
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    best_mae = float("inf")
    best_step = 0
    history = []

    print("\n========== INITIAL EVALUATION ==========")
    initial = evaluate(model, val_loader)

    print(
        f"Initial MAE={initial['mae']:.4f} "
        f"RMSE={initial['rmse']:.4f} "
        f"Prediction std={initial['prediction_std']:.4f}"
    )

    print("\n========== TRAINING ==========")

    model.train()

    for step, batch in enumerate(train_loader, start=1):
        images, densities, counts = batch

        images = images.to(DEVICE)
        densities = densities.to(DEVICE)
        counts = counts.to(DEVICE)

        density_targets = F.avg_pool2d(
            densities, kernel_size=4
        ) * 16.0

        optimizer.zero_grad(set_to_none=True)

        predicted_density, predicted_counts = model(images)

        density_loss = (
            F.mse_loss(predicted_density, density_targets)
            * (128 * 128)
        )

        count_loss = F.smooth_l1_loss(
            predicted_counts, counts
        )

        loss = (
            DENSITY_WEIGHT * density_loss
            + COUNT_WEIGHT * count_loss
        )

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}")

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=5.0
        )

        optimizer.step()

        history.append({
            "step": step,
            "total_loss": float(loss.item()),
            "density_loss": float(density_loss.item()),
            "count_loss": float(count_loss.item()),
            "gradient_norm": float(grad_norm.item()),
        })

        if step % 25 == 0 or step == EPOCH_STEPS:
            result = evaluate(model, val_loader)

            print(
                f"Step {step}/{EPOCH_STEPS} | "
                f"Loss={loss.item():.4f} | "
                f"Density={density_loss.item():.4f} | "
                f"Count={count_loss.item():.4f} | "
                f"MAE={result['mae']:.4f} | "
                f"RMSE={result['rmse']:.4f} | "
                f"Pred std={result['prediction_std']:.4f}"
            )

            if result["mae"] < best_mae:
                best_mae = result["mae"]
                best_step = step

                torch.save({
                    "model_state_dict": model.state_dict(),
                    "best_step": best_step,
                    "best_mae": best_mae,
                    "seed": SEED,
                    "architecture": "MTCDualHeadCNN",
                }, CHECKPOINT_DIR / "dual_head_best.pth")

            model.train()

    print("\n========== BEST CHECKPOINT ==========")

    checkpoint = torch.load(
        CHECKPOINT_DIR / "dual_head_best.pth",
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    pilot_result = evaluate(model, val_loader)

    print("Best step:", best_step)
    print("Pilot MAE:", round(pilot_result["mae"], 6))
    print("Pilot RMSE:", round(pilot_result["rmse"], 6))
    print("Prediction mean:", round(pilot_result["prediction_mean"], 6))
    print("Prediction std:", round(pilot_result["prediction_std"], 6))

    # Save pilot predictions
    pd.DataFrame({
        "validation_dataset_index": val_indices,
        "target": pilot_result["targets"],
        "prediction": pilot_result["predictions"],
        "absolute_error": np.abs(
            pilot_result["predictions"] - pilot_result["targets"]
        ),
    }).to_csv(OUTPUT_DIR / "pilot_predictions.csv", index=False)

    pd.DataFrame(history).to_csv(
        OUTPUT_DIR / "training_history.csv", index=False
    )

    pd.DataFrame([{
        "model": "CNN-DualHead",
        "best_step": best_step,
        "MAE": pilot_result["mae"],
        "RMSE": pilot_result["rmse"],
        "prediction_mean": pilot_result["prediction_mean"],
        "prediction_std": pilot_result["prediction_std"],
        "prediction_min": pilot_result["prediction_min"],
        "prediction_max": pilot_result["prediction_max"],
    }]).to_csv(OUTPUT_DIR / "pilot_summary.csv", index=False)

    print("\nResults saved to:", OUTPUT_DIR)
    print("Checkpoint saved to:", CHECKPOINT_DIR)


if __name__ == "__main__":
    main()
