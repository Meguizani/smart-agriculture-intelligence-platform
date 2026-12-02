from pathlib import Path
import sys
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts/ml"))
sys.path.insert(0, str(ROOT / "scripts/ml/models"))

from datasets.mtc_density_dataset import MTCDensityDataset
from mtc_dual_head import MTCDualHeadCNN


SEED = 42
BATCH_SIZE = 2
TRAIN_SAMPLES = 400
VAL_SAMPLES = 1000
STEPS = 200
LEARNING_RATE = 5e-4
DENSITY_WEIGHT = 5.0
COUNT_WEIGHT = 1.0

DEVICE = torch.device("cpu")
torch.set_num_threads(4)

OUTPUT_DIR = ROOT / "reports/mtc_dual_head_sampling"
CHECKPOINT_DIR = ROOT / "checkpoints/mtc_uav/dual_head_sampling"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_group_weights(counts):
    weights = []

    for count in counts:
        if count == 0:
            weights.append(1.0)
        elif count <= 2:
            weights.append(1.0)
        elif count <= 5:
            weights.append(1.0)
        elif count <= 10:
            weights.append(1.5)
        else:
            weights.append(3.0)

    return torch.as_tensor(weights, dtype=torch.double)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()

    targets = []
    predictions = []

    for images, densities, counts in loader:
        _, predicted_counts = model(images)

        targets.extend(counts.numpy().tolist())
        predictions.extend(predicted_counts.numpy().tolist())

    targets = np.asarray(targets)
    predictions = np.asarray(predictions)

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


def train_experiment(name, model_class, train_loader, val_loader, initial_count):
    print(f"\n========== {name} ==========")

    # Identical model initialization for both experiments
    set_seed(SEED)

    model = model_class(initial_count=initial_count).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_mae = float("inf")
    best_step = 0
    history = []

    for step, batch in enumerate(train_loader, start=1):
        if step > STEPS:
            break

        model.train()

        images, densities, counts = batch

        density_targets = F.avg_pool2d(densities, 4) * 16.0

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
            raise RuntimeError(f"Non-finite loss: {name}, step {step}")

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=5.0
        )

        optimizer.step()

        history.append({
            "model": name,
            "step": step,
            "loss": float(loss.item()),
            "density_loss": float(density_loss.item()),
            "count_loss": float(count_loss.item()),
            "gradient_norm": float(grad_norm.item()),
        })

        if step % 25 == 0 or step == STEPS:
            result = evaluate(model, val_loader)

            print(
                f"{name} | Step {step}/{STEPS} "
                f"| MAE={result['mae']:.4f} "
                f"| RMSE={result['rmse']:.4f} "
                f"| Pred std={result['prediction_std']:.4f}"
            )

            if result["mae"] < best_mae:
                best_mae = result["mae"]
                best_step = step

                torch.save({
                    "model_state_dict": model.state_dict(),
                    "best_step": best_step,
                    "best_mae": best_mae,
                    "seed": SEED,
                    "model_name": name,
                }, CHECKPOINT_DIR / f"{name}.pth")

    checkpoint = torch.load(
        CHECKPOINT_DIR / f"{name}.pth",
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    final_result = evaluate(model, val_loader)

    prediction_df = pd.DataFrame({
        "validation_index": val_indices,
        "target": final_result["targets"],
        "prediction": final_result["predictions"],
    })

    prediction_df["absolute_error"] = abs(
        prediction_df["prediction"] - prediction_df["target"]
    )

    prediction_df.to_csv(
        OUTPUT_DIR / f"{name}_predictions.csv",
        index=False
    )

    pd.DataFrame(history).to_csv(
        OUTPUT_DIR / f"{name}_history.csv",
        index=False
    )

    summary = {
        "model": name,
        "best_step": best_step,
        "MAE": final_result["mae"],
        "RMSE": final_result["rmse"],
        "Bias": final_result["bias"],
        "Prediction_mean": final_result["prediction_mean"],
        "Prediction_std": final_result["prediction_std"],
        "Prediction_min": final_result["prediction_min"],
        "Prediction_max": final_result["prediction_max"],
    }

    print(f"\nBest {name}:")
    for key, value in summary.items():
        print(f"{key}: {value}")

    return summary


if __name__ == "__main__":
    print("========== LOADING DATA ==========")

    train_dataset = MTCDensityDataset(split="train")
    val_dataset = MTCDensityDataset(split="val")

    train_indices = np.random.default_rng(SEED + 1).choice(
        len(train_dataset), TRAIN_SAMPLES, replace=False
    ).tolist()

    global val_indices
    val_indices = np.random.default_rng(SEED).choice(
        len(val_dataset), VAL_SAMPLES, replace=False
    ).tolist()

    train_subset = Subset(train_dataset, train_indices)
    val_subset = Subset(val_dataset, val_indices)

    val_loader = DataLoader(
        val_subset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # Random sampling: each of the 400 patches appears once.
    random_generator = torch.Generator().manual_seed(SEED + 10)

    random_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        sampler=torch.utils.data.RandomSampler(
            train_subset,
            replacement=False,
            generator=random_generator,
        ),
        num_workers=0,
        drop_last=True,
    )

    # Weighted sampling: 400 draws, with replacement.
    subset_counts = (
        train_dataset.manifest.iloc[train_indices]["point_count"]
        .to_numpy()
    )

    sample_weights = get_group_weights(subset_counts)

    weighted_sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=TRAIN_SAMPLES,
        replacement=True,
        generator=torch.Generator().manual_seed(SEED + 10),
    )

    weighted_loader = DataLoader(
        train_subset,
        batch_size=BATCH_SIZE,
        sampler=weighted_sampler,
        num_workers=0,
        drop_last=True,
    )

    initial_count = float(
        train_dataset.manifest["point_count"].mean()
    )

    print("Training candidates:", TRAIN_SAMPLES)
    print("Validation patches:", VAL_SAMPLES)
    print("Initial count:", initial_count)

    print("\nWeighted sampling draw probabilities:")
    print("Weights:", {
        "0": 1.0,
        "1-2": 1.0,
        "3-5": 1.0,
        "6-10": 1.5,
        "11-20": 3.0,
    })

    results = []

    results.append(train_experiment(
        "dual_random",
        MTCDualHeadCNN,
        random_loader,
        val_loader,
        initial_count,
    ))

    results.append(train_experiment(
        "dual_weighted",
        MTCDualHeadCNN,
        weighted_loader,
        val_loader,
        initial_count,
    ))

    summary_df = pd.DataFrame(results)
    summary_df.to_csv(
        OUTPUT_DIR / "sampling_comparison.csv",
        index=False,
    )

    print("\n========== FINAL COMPARISON ==========")
    print(summary_df.to_string(index=False))
    print("\nResults:", OUTPUT_DIR)
    print("Checkpoints:", CHECKPOINT_DIR)
