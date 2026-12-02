from pathlib import Path
import sys
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset, RandomSampler

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "scripts/ml"))
sys.path.insert(0, str(ROOT / "scripts/ml/models"))

from datasets.mtc_density_dataset import MTCDensityDataset
from mtc_density_only import MTCDensityOnlyCNN
from mtc_empty_loss import compute_mtc_loss


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42
BATCH_SIZE = 2
TRAIN_SAMPLES = 400
VAL_SAMPLES = 1000
STEPS = 200

LEARNING_RATE = 1e-4
DENSITY_WEIGHT = 5.0
CONSISTENCY_WEIGHT = 0.1
EMPTY_WEIGHT = 0.05
GRAD_CLIP = 5.0

DEVICE = torch.device("cpu")
torch.set_num_threads(4)

CHECKPOINT_DIR = ROOT / "checkpoints/mtc_uav/density_empty_005"
OUTPUT_DIR = ROOT / "reports/mtc_density_empty_005"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_CHECKPOINT = (
    ROOT / "checkpoints/mtc_uav/dual_head_sampling/dual_random.pth"
)

BEST_CHECKPOINT = CHECKPOINT_DIR / "density_empty_005_best.pth"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

@torch.no_grad()
def evaluate(model, loader):
    model.eval()

    targets = []
    predictions = []

    for images, densities, counts in loader:
        images = images.to(DEVICE)

        predicted_density = model(images)

        # Count is obtained only by integrating density
        predicted_counts = predicted_density.sum(
            dim=(1, 2, 3)
        )

        targets.extend(counts.numpy().tolist())
        predictions.extend(predicted_counts.cpu().numpy().tolist())

    targets = np.asarray(targets)
    predictions = np.asarray(predictions)

    errors = predictions - targets

    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "Bias": float(np.mean(errors)),
        "prediction_mean": float(predictions.mean()),
        "prediction_std": float(predictions.std()),
        "Correlation": float(np.corrcoef(targets, predictions)[0, 1]),
        "targets": targets,
        "predictions": predictions,
    }


# --------------------------------------------------
# Load data
# --------------------------------------------------

def main():

    print("========== LOADING DATA ==========")

    train_dataset = MTCDensityDataset(split="train")
    val_dataset = MTCDensityDataset(split="val")

    train_indices = np.random.default_rng(SEED + 1).choice(
        len(train_dataset),
        TRAIN_SAMPLES,
        replace=False
    ).tolist()

    val_indices = np.random.default_rng(SEED).choice(
        len(val_dataset),
        VAL_SAMPLES,
        replace=False
    ).tolist()

    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(val_dataset, val_indices)

    train_generator = torch.Generator().manual_seed(SEED + 10)

    sampler = RandomSampler(
        train_subset,
        replacement=False,
        generator=train_generator
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Train samples:", len(train_subset))
    print("Validation samples:", len(val_subset))


    # --------------------------------------------------
    # Initialize from Dual Random density branch
    # --------------------------------------------------

    print("\n========== LOADING BASELINE WEIGHTS ==========")

    if not BASE_CHECKPOINT.exists():
        raise FileNotFoundError(BASE_CHECKPOINT)

    base = torch.load(
        BASE_CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    model = MTCDensityOnlyCNN().to(DEVICE)

    baseline_state = base["model_state_dict"]

    density_state = {
        key: value
        for key, value in baseline_state.items()
        if key.startswith(
            ("encoder1.", "encoder2.", "encoder3.", "density_head.")
        )
    }

    incompatible = model.load_state_dict(
        density_state,
        strict=True
    )

    print("Encoder and density weights loaded.")
    print("Baseline checkpoint:", BASE_CHECKPOINT)
    print("Baseline best step:", base["best_step"])
    print("Baseline MAE:", base["best_mae"])


    # --------------------------------------------------
    # Optimizer
    # --------------------------------------------------

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_mae = float("inf")
    best_step = 0
    history = []

    print("\n========== TRAINING ==========")

    model.train()

    for step, (images, densities, counts) in enumerate(
        train_loader,
        start=1
    ):

        if step > STEPS:
            break

        images = images.to(DEVICE)
        densities = densities.to(DEVICE)
        counts = counts.to(DEVICE)

        density_targets = F.avg_pool2d(
            densities, kernel_size=4
        ) * 16.0

        optimizer.zero_grad(set_to_none=True)

        predicted_density = model(images)

        loss_components = compute_mtc_loss(
            predicted_density,
            density_targets,
            counts,
            density_weight=DENSITY_WEIGHT,
            consistency_weight=CONSISTENCY_WEIGHT,
            empty_weight=EMPTY_WEIGHT
        )

        loss = loss_components["loss"]
        density_loss = loss_components["density_loss"]
        consistency_loss = loss_components["consistency_loss"]
        empty_loss = loss_components["empty_loss"]

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss at step {step}"
            )

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=GRAD_CLIP
        )

        optimizer.step()

        history.append({
            "step": step,
            "loss": loss.item(),
            "density_loss": density_loss.item(),
            "consistency_loss": consistency_loss.item(),
            "empty_loss": empty_loss.item(),
            "gradient_norm_before_clip": float(grad_norm),
        })

        if step % 25 == 0 or step == STEPS:

            result = evaluate(model, val_loader)

            print(
                f"Step {step}/{STEPS} "
                f"| MAE={result['MAE']:.4f} "
                f"| RMSE={result['RMSE']:.4f} "
                f"| Bias={result['Bias']:.4f} "
                f"| Pred std={result['prediction_std']:.4f}"
            )

            if result["MAE"] < best_mae:
                best_mae = result["MAE"]
                best_step = step

                torch.save({
                    "model_state_dict": model.state_dict(),
                    "best_step": best_step,
                    "best_mae": best_mae,
                    "seed": SEED,
                    "density_weight": DENSITY_WEIGHT,
                    "consistency_weight": CONSISTENCY_WEIGHT,
                    "empty_weight": EMPTY_WEIGHT,
                    "baseline_checkpoint": str(BASE_CHECKPOINT),
                }, BEST_CHECKPOINT)

            model.train()


    # --------------------------------------------------
    # Load best checkpoint
    # --------------------------------------------------

    print("\n========== FINAL EVALUATION ==========")

    checkpoint = torch.load(
        BEST_CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    result = evaluate(model, val_loader)

    print("Best step:", checkpoint["best_step"])
    print("Best MAE:", result["MAE"])
    print("RMSE:", result["RMSE"])
    print("Bias:", result["Bias"])
    print("Prediction mean:", result["prediction_mean"])
    print("Prediction std:", result["prediction_std"])
    print("Correlation:", result["Correlation"])


    # --------------------------------------------------
    # Save predictions and history
    # --------------------------------------------------

    predictions_df = pd.DataFrame({
        "validation_index": val_indices,
        "target": result["targets"],
        "prediction": result["predictions"],
    })

    predictions_df["absolute_error"] = abs(
        predictions_df["prediction"] - predictions_df["target"]
    )

    predictions_df.to_csv(
        OUTPUT_DIR / "density_empty_005_predictions.csv",
        index=False
    )

    pd.DataFrame(history).to_csv(
        OUTPUT_DIR / "density_empty_005_history.csv",
        index=False
    )

    summary = {
        "model": "Density-Driven CNN with Count Consistency",
        "best_step": checkpoint["best_step"],
        "MAE": result["MAE"],
        "RMSE": result["RMSE"],
        "Bias": result["Bias"],
        "Prediction_mean": result["prediction_mean"],
        "Prediction_std": result["prediction_std"],
        "Correlation": result["Correlation"],
        "density_weight": DENSITY_WEIGHT,
        "consistency_weight": CONSISTENCY_WEIGHT,
        "empty_weight": EMPTY_WEIGHT,
    }

    pd.DataFrame([summary]).to_csv(
        OUTPUT_DIR / "density_empty_005_summary.csv",
        index=False
    )

    print("\n========== OUTPUT FILES ==========")
    print("Checkpoint:", BEST_CHECKPOINT)
    print("Predictions:", OUTPUT_DIR / "density_empty_005_predictions.csv")
    print("History:", OUTPUT_DIR / "density_empty_005_history.csv")
    print("Summary:", OUTPUT_DIR / "density_empty_005_summary.csv")


if __name__ == "__main__":
    set_seed(SEED)
    main()
