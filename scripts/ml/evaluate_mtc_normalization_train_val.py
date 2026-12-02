
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, Subset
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

SEED = 42
BATCH_SIZE = 2
NUM_THREADS = 4
DEVICE = torch.device("cpu")

CHECKPOINT_DIR = (
    ROOT / "checkpoints" / "mtc_uav" / "normalization"
)

OUTPUT_DIR = ROOT / "reports" / "mtc_normalization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(NUM_THREADS)

# Recreate exactly the same subsets as the training experiment.
train_dataset = MTCDensityDataset(split="train")
val_dataset = MTCDensityDataset(split="val")

train_rng = np.random.default_rng(SEED + 1)
train_indices = train_rng.choice(
    len(train_dataset), 400, replace=False
).tolist()

val_rng = np.random.default_rng(SEED)
val_indices = val_rng.choice(
    len(val_dataset), 1000, replace=False
).tolist()

train_loader = DataLoader(
    Subset(train_dataset, train_indices),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

val_loader = DataLoader(
    Subset(val_dataset, val_indices),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

MODEL_CLASSES = {
    "CNN-BN": (MTCDensityCNN_BN, "cnn_bn.pth"),
    "CNN-NoBN": (MTCDensityCNN_NoBN, "cnn_nobn.pth"),
    "CNN-GN": (MTCDensityCNN_GN, "cnn_gn.pth"),
}


@torch.no_grad()
def evaluate(model, loader):
    model.eval()

    targets = []
    predictions = []

    for images, densities, counts in loader:
        images = images.to(DEVICE)

        output = model(images)
        predicted_counts = count_from_density(output)

        targets.extend(counts.numpy().tolist())
        predictions.extend(
            predicted_counts.cpu().numpy().tolist()
        )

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


rows = []

print("\n========== TRAIN / VALIDATION COMPARISON ==========")

for name, (model_class, filename) in MODEL_CLASSES.items():
    checkpoint_path = CHECKPOINT_DIR / filename

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model = model_class().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    print(f"\n{name} | Best step: {checkpoint['best_step']}")

    for split_name, loader in [
        ("Train", train_loader),
        ("Validation", val_loader),
    ]:
        metrics = evaluate(model, loader)

        print(f"\n{split_name}:")
        for key, value in metrics.items():
            print(f"{key:18s}: {value:.5f}")

        rows.append({
            "model": name,
            "split": split_name,
            "best_step": checkpoint["best_step"],
            **metrics,
        })

    del model

results = pd.DataFrame(rows)

results.to_csv(
    OUTPUT_DIR / "train_val_comparison.csv",
    index=False
)

print("\n========== FINAL TABLE ==========")
print(
    results[
        [
            "model",
            "split",
            "MAE",
            "RMSE",
            "Pearson",
            "Spearman",
            "Prediction_std",
        ]
    ].round(4).to_string(index=False)
)

print("\nSaved:",
      OUTPUT_DIR / "train_val_comparison.csv")
