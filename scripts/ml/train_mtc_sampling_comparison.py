from pathlib import Path
import sys
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts" / "ml"))

from datasets.mtc_density_dataset import MTCDensityDataset
from models.mtc_cnn import MTCDensityCNN, count_from_density


# ==================================================
# CONFIGURATION
# ==================================================

SEED = 42
BATCH_SIZE = 2
TRAIN_SAMPLES = 400
TRAIN_STEPS = TRAIN_SAMPLES // BATCH_SIZE
VAL_SAMPLES = 1000
NUM_THREADS = 4

DEVICE = torch.device("cpu")

OUTPUT_DIR = ROOT / "reports" / "mtc_sampling"
CHECKPOINT_DIR = ROOT / "checkpoints" / "mtc_uav" / "sampling"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

BINS = [-1, 0, 2, 5, 10, 20]
LABELS = ["0", "1-2", "3-5", "6-10", "11-17"]

torch.set_num_threads(NUM_THREADS)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==================================================
# DATASETS
# ==================================================

print("\n========== LOADING DATA ==========")

train_dataset = MTCDensityDataset(split="train")
val_dataset = MTCDensityDataset(split="val")

train_counts = train_dataset.manifest["point_count"].to_numpy()

# Fixed random validation subset, identical for both models.
rng = np.random.default_rng(SEED)
val_indices = rng.choice(
    len(val_dataset),
    size=VAL_SAMPLES,
    replace=False
).tolist()

val_subset = Subset(val_dataset, val_indices)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Train patches:", len(train_dataset))
print("Validation patches:", len(val_dataset))
print("Fixed validation sample:", VAL_SAMPLES)
print("Training samples per model:", TRAIN_SAMPLES)
print("Training steps per model:", TRAIN_STEPS)


# ==================================================
# SAMPLER
# ==================================================

train_groups = pd.cut(
    train_counts,
    bins=BINS,
    labels=LABELS
)

group_counts = train_groups.value_counts().reindex(
    LABELS,
    fill_value=0
)

print("\n========== TRAIN GROUP DISTRIBUTION ==========")
print(group_counts.to_string())

# Inverse square-root frequency, capped at 3.5.
max_frequency = group_counts.max()

group_weights = {
    group: min(
        float(np.sqrt(max_frequency / group_counts[group])),
        3.5
    )
    for group in LABELS
}

sample_weights = np.array([
    group_weights[str(group)]
    for group in train_groups
], dtype=np.float64)

sampler = WeightedRandomSampler(
    weights=torch.as_tensor(sample_weights, dtype=torch.double),
    num_samples=TRAIN_SAMPLES,
    replacement=True
)

print("\n========== SAMPLING WEIGHTS ==========")
for group in LABELS:
    print(f"{group:6s}: {group_weights[group]:.3f}")


# ==================================================
# MODEL INITIALIZATION
# ==================================================

def build_model():
    model = MTCDensityCNN()

    final_conv = model.regression[1]

    mean_count = float(train_counts.mean())
    mean_density = mean_count / (128 * 128)
    bias = np.log(np.expm1(mean_density))

    torch.nn.init.normal_(
        final_conv.weight,
        mean=0.0,
        std=0.001
    )
    torch.nn.init.constant_(final_conv.bias, float(bias))

    return model.to(DEVICE)


# ==================================================
# EVALUATION
# ==================================================

@torch.no_grad()
def evaluate(model):
    model.eval()

    all_targets = []
    all_predictions = []

    for images, densities, counts in val_loader:
        images = images.to(DEVICE)

        predicted_density = model(images)
        predicted_counts = count_from_density(predicted_density)

        all_targets.extend(counts.numpy().tolist())
        all_predictions.extend(predicted_counts.cpu().numpy().tolist())

    targets = np.asarray(all_targets)
    predictions = np.asarray(all_predictions)

    errors = predictions - targets

    result = {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "targets": targets,
        "predictions": predictions,
    }

    groups = pd.cut(
        targets,
        bins=BINS,
        labels=LABELS
    )

    group_mae = {}

    for group in LABELS:
        mask = np.asarray(groups == group)

        group_mae[group] = (
            float(np.mean(np.abs(errors[mask])))
            if mask.any()
            else float("nan")
        )

    result["group_mae"] = group_mae

    return result


# ==================================================
# TRAINING
# ==================================================

def train_experiment(name, use_balanced_sampling):
    print(f"\n========== EXPERIMENT: {name} ==========")

    set_seed(SEED)

    if use_balanced_sampling:
        loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=0,
            drop_last=True
        )
    else:
        loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            drop_last=True
        )

    model = build_model()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=5e-4
    )

    iterator = iter(loader)
    losses = []
    count_losses = []

    model.train()

    for step in range(1, TRAIN_STEPS + 1):
        try:
            images, densities, counts = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            images, densities, counts = next(iterator)

        images = images.to(DEVICE)
        densities = densities.to(DEVICE)
        counts = counts.to(DEVICE)

        targets = F.avg_pool2d(densities, 4) * 16

        optimizer.zero_grad(set_to_none=True)

        predicted_density = model(images)
        predicted_counts = count_from_density(predicted_density)

        density_loss = (
            F.mse_loss(predicted_density, targets) * (128 * 128)
        )

        count_loss = F.smooth_l1_loss(
            predicted_counts,
            counts
        )

        loss = 5.0 * density_loss + count_loss

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss.")

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        if step % 50 == 0:
            print(
                f"[DIAGNOSTIC] "
                f"Step={step} | "
                f"DensityLoss={density_loss.item():.6f} | "
                f"CountLoss={count_loss.item():.6f} | "
                f"GradNorm={float(grad_norm):.4f} | "
                f"PredCountMax={predicted_counts.max().item():.4f} | "
                f"PredCountMean={predicted_counts.mean().item():.4f}"
            )

        losses.append(loss.item())
        count_losses.append(count_loss.item())

        if step % 50 == 0 or step == TRAIN_STEPS:
            print(
                f"Step {step:03d}/{TRAIN_STEPS} | "
                f"Loss={np.mean(losses[-50:]):.5f} | "
                f"CountLoss={np.mean(count_losses[-50:]):.5f}"
            )

    metrics = evaluate(model)

    checkpoint = CHECKPOINT_DIR / f"{name.lower()}.pth"
    torch.save(model.state_dict(), checkpoint)

    print("\nValidation results:")
    print(f"MAE:  {metrics['mae']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")

    print("\nMAE by count group:")
    for group, value in metrics["group_mae"].items():
        print(f"{group:6s}: {value:.4f}")

    print("Checkpoint:", checkpoint)

    del model

    return metrics


# ==================================================
# RUN BOTH EXPERIMENTS
# ==================================================

random_metrics = train_experiment(
    "Random",
    use_balanced_sampling=False
)

balanced_metrics = train_experiment(
    "Balanced",
    use_balanced_sampling=True
)


# ==================================================
# SAVE RESULTS
# ==================================================

summary = pd.DataFrame([
    {
        "experiment": "Random",
        "MAE": random_metrics["mae"],
        "RMSE": random_metrics["rmse"],
    },
    {
        "experiment": "Balanced",
        "MAE": balanced_metrics["mae"],
        "RMSE": balanced_metrics["rmse"],
    },
])

summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)

group_results = pd.DataFrame({
    "group": LABELS,
    "random_MAE": [
        random_metrics["group_mae"][g] for g in LABELS
    ],
    "balanced_MAE": [
        balanced_metrics["group_mae"][g] for g in LABELS
    ],
})

group_results.to_csv(
    OUTPUT_DIR / "group_comparison.csv",
    index=False
)

predictions = pd.DataFrame({
    "true_count": random_metrics["targets"],
    "random_prediction": random_metrics["predictions"],
    "balanced_prediction": balanced_metrics["predictions"],
})

predictions.to_csv(
    OUTPUT_DIR / "predictions.csv",
    index=False
)

print("\n========== FINAL COMPARISON ==========")
print(summary.to_string(index=False))

print("\n========== GROUP COMPARISON ==========")
print(group_results.to_string(index=False))

print("\nResults saved in:", OUTPUT_DIR)
