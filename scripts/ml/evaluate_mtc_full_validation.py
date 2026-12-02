
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from scipy.stats import pearsonr, spearmanr

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts" / "ml"))

from datasets.mtc_density_dataset import MTCDensityDataset
from models.mtc_cnn_variants import (
    MTCDensityCNN_BN,
    MTCDensityCNN_NoBN,
    MTCDensityCNN_GN,
)
from models.mtc_cnn import count_from_density


# ============================================================
# CONFIGURATION
# ============================================================

BATCH_SIZE = 4
NUM_THREADS = 4
DEVICE = torch.device("cpu")

CHECKPOINT_DIR = (
    ROOT / "checkpoints" / "mtc_uav" / "normalization"
)

OUTPUT_DIR = ROOT / "reports" / "mtc_normalization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(NUM_THREADS)

MODEL_CLASSES = {
    "CNN-BN": (MTCDensityCNN_BN, "cnn_bn.pth"),
    "CNN-GN": (MTCDensityCNN_GN, "cnn_gn.pth"),
    "CNN-NoBN": (MTCDensityCNN_NoBN, "cnn_nobn.pth"),
}

GROUP_BINS = [-1, 0, 2, 5, 10, 20]
GROUP_LABELS = ["0", "1-2", "3-5", "6-10", "11-20"]


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(targets, predictions):
    y = np.asarray(targets, dtype=np.float64)
    p = np.asarray(predictions, dtype=np.float64)

    errors = p - y

    if np.std(p) > 1e-10 and np.std(y) > 1e-10:
        pearson = pearsonr(y, p).statistic
        spearman = spearmanr(y, p).statistic
    else:
        pearson = np.nan
        spearman = np.nan

    return {
        "N": len(y),
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2)),
        "Bias": np.mean(errors),
        "Pearson": pearson,
        "Spearman": spearman,
        "Target_mean": y.mean(),
        "Prediction_mean": p.mean(),
        "Prediction_std": p.std(),
        "Prediction_min": p.min(),
        "Prediction_max": p.max(),
    }


def evaluate_groups(model_name, targets, predictions):
    y = np.asarray(targets, dtype=np.float64)
    p = np.asarray(predictions, dtype=np.float64)

    groups = pd.cut(
        y,
        bins=GROUP_BINS,
        labels=GROUP_LABELS
    )

    rows = []

    for group in GROUP_LABELS:
        mask = np.asarray(groups == group)

        if mask.sum() == 0:
            continue

        metrics = calculate_metrics(y[mask], p[mask])

        rows.append({
            "model": model_name,
            "count_group": group,
            **metrics,
        })

    return rows


# ============================================================
# LOAD FULL VALIDATION DATASET
# ============================================================

print("\n========== LOADING VALIDATION DATASET ==========")

val_dataset = MTCDensityDataset(split="val")

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)

print("Validation patches:", len(val_dataset))
print("Batch size:", BATCH_SIZE)
print("Number of batches:", len(val_loader))
print("Device:", DEVICE)


# ============================================================
# LOAD TRAINING DISTRIBUTION FOR BASELINES
# ============================================================

train_dataset = MTCDensityDataset(split="train")

train_counts = train_dataset.manifest[
    "point_count"
].to_numpy(dtype=np.float64)

baseline_mean = float(train_counts.mean())
baseline_median = float(np.median(train_counts))

print("\n========== BASELINES ==========")
print(f"Training mean:   {baseline_mean:.5f}")
print(f"Training median: {baseline_median:.5f}")


# ============================================================
# EVALUATE MODELS
# ============================================================

all_summary_rows = []
all_group_rows = []
all_prediction_frames = []

for model_name, (model_class, checkpoint_name) in MODEL_CLASSES.items():

    checkpoint_path = CHECKPOINT_DIR / checkpoint_name

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("CHECKPOINT:", checkpoint_path)
    print("=" * 60)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model = model_class().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    print("Best training step:", checkpoint["best_step"])
    print("Recorded best MAE:", checkpoint["best_mae"])
    print("Recorded best RMSE:", checkpoint["best_rmse"])

    targets = []
    predictions = []

    with torch.no_grad():

        for batch_idx, (images, densities, counts) in enumerate(val_loader):

            images = images.to(DEVICE)

            density_output = model(images)

            predicted_counts = count_from_density(
                density_output
            ).view(-1)

            batch_predictions = predicted_counts.cpu().numpy()
            batch_targets = counts.numpy()

            if not np.isfinite(batch_predictions).all():
                raise ValueError(
                    f"Non-finite predictions detected in {model_name}, "
                    f"batch {batch_idx}"
                )

            targets.extend(batch_targets.tolist())
            predictions.extend(batch_predictions.tolist())

            if (batch_idx + 1) % 1000 == 0:
                print(
                    f"Processed {batch_idx + 1}/{len(val_loader)} batches"
                )

    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)

    if len(targets) != len(val_dataset):
        raise RuntimeError(
            f"Expected {len(val_dataset)} predictions, "
            f"got {len(targets)}"
        )

    metrics = calculate_metrics(targets, predictions)

    print("\nGLOBAL METRICS:")
    for key, value in metrics.items():
        print(f"{key:20s}: {value:.6f}")

    all_summary_rows.append({
        "model": model_name,
        "checkpoint": checkpoint_name,
        "best_step": checkpoint["best_step"],
        **metrics,
    })

    all_group_rows.extend(
        evaluate_groups(model_name, targets, predictions)
    )

    all_prediction_frames.append(
        pd.DataFrame({
            "validation_index": np.arange(len(targets)),
            "model": model_name,
            "target_count": targets,
            "predicted_count": predictions,
            "absolute_error": np.abs(predictions - targets),
            "error": predictions - targets,
        })
    )

    del model
    del checkpoint

    print(f"\n{model_name} evaluation completed.")


# ============================================================
# EVALUATE BASELINES ON THE SAME VALIDATION PATCHES
# ============================================================

print("\n========== BASELINE EVALUATION ==========")

# The validation order is preserved by shuffle=False.
validation_targets = (
    val_dataset.manifest["point_count"]
    .to_numpy(dtype=np.float64)
)

baseline_predictions = {
    "Baseline-Mean": np.full(
        len(validation_targets), baseline_mean
    ),
    "Baseline-Median": np.full(
        len(validation_targets), baseline_median
    ),
}

for baseline_name, baseline_values in baseline_predictions.items():

    metrics = calculate_metrics(
        validation_targets,
        baseline_values
    )

    print(f"\n{baseline_name}")

    for key, value in metrics.items():
        print(f"{key:20s}: {value:.6f}")

    all_summary_rows.append({
        "model": baseline_name,
        "checkpoint": "None",
        "best_step": np.nan,
        **metrics,
    })

    all_group_rows.extend(
        evaluate_groups(
            baseline_name,
            validation_targets,
            baseline_values
        )
    )

    all_prediction_frames.append(
        pd.DataFrame({
            "validation_index": np.arange(len(validation_targets)),
            "model": baseline_name,
            "target_count": validation_targets,
            "predicted_count": baseline_values,
            "absolute_error": np.abs(
                baseline_values - validation_targets
            ),
            "error": baseline_values - validation_targets,
        })
    )


# ============================================================
# SAVE RESULTS
# ============================================================

summary_df = pd.DataFrame(all_summary_rows)
groups_df = pd.DataFrame(all_group_rows)
predictions_df = pd.concat(
    all_prediction_frames,
    ignore_index=True
)

summary_path = OUTPUT_DIR / "full_validation_comparison.csv"
groups_path = OUTPUT_DIR / "full_validation_group_metrics.csv"
predictions_path = OUTPUT_DIR / "full_validation_predictions.csv"

summary_df.to_csv(summary_path, index=False)
groups_df.to_csv(groups_path, index=False)
predictions_df.to_csv(predictions_path, index=False)


# ============================================================
# FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("FINAL GLOBAL COMPARISON - FULL VALIDATION")
print("=" * 75)

columns = [
    "model",
    "N",
    "MAE",
    "RMSE",
    "Bias",
    "Pearson",
    "Spearman",
    "Prediction_std",
]

print(
    summary_df[columns]
    .round(4)
    .to_string(index=False)
)

print("\n========== GROUP METRICS ==========")

print(
    groups_df[
        ["model", "count_group", "N", "MAE", "RMSE"]
    ]
    .round(4)
    .to_string(index=False)
)

print("\n========== SAVED FILES ==========")
print(summary_path)
print(groups_path)
print(predictions_path)

print("\nFULL VALIDATION EVALUATION COMPLETED.")
