
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "scripts" / "ml"))

from datasets.mtc_density_dataset import MTCDensityDataset


SEED = 42
TRAIN_SAMPLES = 400
VAL_SAMPLES = 1000

OUTPUT_DIR = ROOT / "reports" / "mtc_normalization"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD DATA
# ==========================================

print("\n========== LOADING DATA ==========")

train_dataset = MTCDensityDataset(split="train")
val_dataset = MTCDensityDataset(split="val")

train_counts = train_dataset.manifest[
    "point_count"
].to_numpy(dtype=np.float64)

val_counts = val_dataset.manifest[
    "point_count"
].to_numpy(dtype=np.float64)


# Reproduce exact training subset.
train_rng = np.random.default_rng(SEED + 1)

train_indices = train_rng.choice(
    len(train_dataset),
    TRAIN_SAMPLES,
    replace=False
)

# Reproduce exact validation subset.
val_rng = np.random.default_rng(SEED)

val_indices = val_rng.choice(
    len(val_dataset),
    VAL_SAMPLES,
    replace=False
)

train_sample = train_counts[train_indices]
val_sample = val_counts[val_indices]


# ==========================================
# BASELINE METRICS
# ==========================================

def calculate_metrics(targets, prediction):
    predictions = np.full(
        len(targets),
        prediction,
        dtype=np.float64
    )

    errors = predictions - targets

    return {
        "prediction": float(prediction),
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "Bias": float(np.mean(errors)),
    }


# ==========================================
# EXPERIMENTS
# ==========================================

baselines = {
    "Sample400_Mean": train_sample.mean(),
    "Sample400_Median": np.median(train_sample),
    "FullTrain_Mean": train_counts.mean(),
    "FullTrain_Median": np.median(train_counts),
}

rows = []

print("\n========== BASELINE COMPARISON ==========")

print("Training sample size:", len(train_sample))
print("Validation sample size:", len(val_sample))

for name, prediction in baselines.items():

    result = calculate_metrics(
        val_sample,
        prediction
    )

    rows.append({
        "baseline": name,
        **result
    })

    print(f"\n{name}")
    for key, value in result.items():
        print(f"{key:15s}: {value:.5f}")


# ==========================================
# DATA DISTRIBUTION
# ==========================================

print("\n========== DATA DISTRIBUTION ==========")

for name, values in [
    ("Train 400", train_sample),
    ("Train 28000", train_counts),
    ("Validation 1000", val_sample),
    ("Validation 14840", val_counts),
]:
    print(f"\n{name}")
    print("Mean:", round(values.mean(), 5))
    print("Median:", round(np.median(values), 5))
    print("Std:", round(values.std(), 5))
    print("Min:", values.min())
    print("Max:", values.max())


# ==========================================
# SAVE RESULTS
# ==========================================

results = pd.DataFrame(rows)

results.to_csv(
    OUTPUT_DIR / "baseline_comparison.csv",
    index=False
)

print("\nSaved:")
print(OUTPUT_DIR / "baseline_comparison.csv")

print("\nBASELINE EXPERIMENT COMPLETED.")
