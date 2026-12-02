
from pathlib import Path
import sys
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts" / "ml"))

from datasets.mtc_density_dataset import MTCDensityDataset
from models.mtc_cnn_variants import (
    MTCDensityCNN_BN,
    MTCDensityCNN_NoBN,
    MTCDensityCNN_GN,
)
from models.mtc_cnn import count_from_density


# ==================================================
# CONFIGURATION
# ==================================================

SEED = 42
BATCH_SIZE = 2
TRAIN_SAMPLES = 400
TRAIN_STEPS = TRAIN_SAMPLES // BATCH_SIZE
VAL_SAMPLES = 1000
NUM_THREADS = 4
EVAL_EVERY = 25
LEARNING_RATE = 5e-4

DEVICE = torch.device("cpu")

OUTPUT_DIR = ROOT / "reports" / "mtc_normalization"
CHECKPOINT_DIR = (
    ROOT / "checkpoints" / "mtc_uav" / "normalization"
)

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

if TRAIN_SAMPLES > len(train_dataset):
    raise ValueError("TRAIN_SAMPLES exceeds dataset size.")

if VAL_SAMPLES > len(val_dataset):
    raise ValueError("VAL_SAMPLES exceeds validation size.")

# Same fixed training indices for every architecture.
train_rng = np.random.default_rng(SEED + 1)

train_indices = train_rng.choice(
    len(train_dataset),
    size=TRAIN_SAMPLES,
    replace=False
).tolist()

train_subset = Subset(train_dataset, train_indices)

train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    drop_last=True
)

# Same validation indices as previous sampling experiment.
val_rng = np.random.default_rng(SEED)

val_indices = val_rng.choice(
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
print("Fixed training sample:", TRAIN_SAMPLES)
print("Fixed validation sample:", VAL_SAMPLES)
print("Training steps:", TRAIN_STEPS)


# ==================================================
# MODEL INITIALIZATION
# ==================================================

MODEL_CLASSES = {
    "CNN-BN": MTCDensityCNN_BN,
    "CNN-NoBN": MTCDensityCNN_NoBN,
    "CNN-GN": MTCDensityCNN_GN,
}


def build_models_with_common_weights():
    """
    Initialize the three models with identical convolution
    weights wherever tensor shapes match.

    This reduces initialization differences between variants.
    """

    set_seed(SEED)

    reference = MTCDensityCNN_BN().to(DEVICE)

    models = {
        name: model_class().to(DEVICE)
        for name, model_class in MODEL_CLASSES.items()
    }

    # Copy common convolution weights from the BN reference.
    reference_modules = dict(reference.named_modules())

    for model in models.values():
        modules = dict(model.named_modules())

        with torch.no_grad():
            for name, module in modules.items():
                reference_module = reference_modules.get(name)

                if (
                    isinstance(module, nn.Conv2d)
                    and isinstance(reference_module, nn.Conv2d)
                    and module.weight.shape == reference_module.weight.shape
                ):
                    module.weight.copy_(reference_module.weight)

                    if module.bias is not None:
                        module.bias.zero_()

    # Common final regression head initialization.
    mean_count = float(train_counts.mean())
    mean_density = mean_count / (128 * 128)

    initial_bias = np.log(np.expm1(mean_density))

    set_seed(SEED + 100)

    common_head_weight = torch.empty(1, 64, 1, 1)
    nn.init.normal_(common_head_weight, mean=0.0, std=0.001)

    for model in models.values():
        final_conv = model.regression[1]

        with torch.no_grad():
            final_conv.weight.copy_(common_head_weight)
            nn.init.constant_(final_conv.bias, float(initial_bias))

    return models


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
        all_predictions.extend(
            predicted_counts.cpu().numpy().tolist()
        )

    targets = np.asarray(all_targets, dtype=np.float64)
    predictions = np.asarray(all_predictions, dtype=np.float64)

    errors = predictions - targets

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

    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "targets": targets,
        "predictions": predictions,
        "group_mae": group_mae,
    }


# ==================================================
# TRAINING
# ==================================================

def train_model(name, model):
    print(f"\n========== TRAINING {name} ==========")

    # Same initialization of optimizer randomness for each run.
    set_seed(SEED + 200)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_mae = float("inf")
    best_step = 0
    best_result = None
    history = []

    model.train()

    for step, batch in enumerate(train_loader, start=1):
        if step > TRAIN_STEPS:
            break

        images, densities, counts = batch

        images = images.to(DEVICE)
        densities = densities.to(DEVICE)
        counts = counts.to(DEVICE)

        # Preserve total density mass after downsampling.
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
            raise RuntimeError(
                f"{name}: non-finite loss at step {step}"
            )

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        history.append({
            "model": name,
            "step": step,
            "loss": float(loss.item()),
            "density_loss": float(density_loss.item()),
            "count_loss": float(count_loss.item()),
            "grad_norm": float(grad_norm.item()),
        })

        if step % EVAL_EVERY == 0 or step == TRAIN_STEPS:
            result = evaluate(model)

            print(
                f"{name} | Step {step}/{TRAIN_STEPS} "
                f"| Loss {loss.item():.4f} "
                f"| MAE {result['mae']:.4f} "
                f"| RMSE {result['rmse']:.4f}"
            )

            if result["mae"] < best_mae:
                best_mae = result["mae"]
                best_step = step
                best_result = result

                torch.save(
                    {
                        "model_name": name,
                        "model_state_dict": model.state_dict(),
                        "best_step": best_step,
                        "best_mae": best_mae,
                        "best_rmse": result["rmse"],
                        "seed": SEED,
                    },
                    CHECKPOINT_DIR / f"{name.lower().replace('-', '_')}.pth"
                )

            model.train()

    if best_result is None:
        raise RuntimeError(f"No validation result for {name}")

    print(
        f"\nBest {name}: "
        f"step={best_step}, "
        f"MAE={best_result['mae']:.4f}, "
        f"RMSE={best_result['rmse']:.4f}"
    )

    prediction_rows = []

    for i, (target, prediction) in enumerate(
        zip(
            best_result["targets"],
            best_result["predictions"]
        )
    ):
        prediction_rows.append({
            "model": name,
            "validation_position": i,
            "validation_dataset_index": val_indices[i],
            "target": float(target),
            "prediction": float(prediction),
            "absolute_error": float(abs(prediction - target)),
        })

    return {
        "model": name,
        "best_step": best_step,
        "mae": best_result["mae"],
        "rmse": best_result["rmse"],
        "prediction_mean": float(
            best_result["predictions"].mean()
        ),
        "prediction_std": float(
            best_result["predictions"].std()
        ),
        "prediction_min": float(
            best_result["predictions"].min()
        ),
        "prediction_max": float(
            best_result["predictions"].max()
        ),
        "group_mae": best_result["group_mae"],
        "predictions": prediction_rows,
        "history": history,
    }


# ==================================================
# RUN ALL EXPERIMENTS
# ==================================================

print("\n========== BUILDING MODELS ==========")

models = build_models_with_common_weights()

for name, model in models.items():
    print(
        f"{name}: "
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,} "
        "trainable parameters"
    )

summary_rows = []
group_rows = []
prediction_rows = []
history_rows = []

for name, model in models.items():
    result = train_model(name, model)

    summary_rows.append({
        key: value
        for key, value in result.items()
        if key not in ("group_mae", "predictions", "history")
    })

    for group, mae in result["group_mae"].items():
        group_rows.append({
            "model": name,
            "count_group": group,
            "mae": mae,
        })

    prediction_rows.extend(result["predictions"])
    history_rows.extend(result["history"])


# ==================================================
# SAVE RESULTS
# ==================================================

pd.DataFrame(summary_rows).to_csv(
    OUTPUT_DIR / "summary.csv",
    index=False
)

pd.DataFrame(group_rows).to_csv(
    OUTPUT_DIR / "group_comparison.csv",
    index=False
)

pd.DataFrame(prediction_rows).to_csv(
    OUTPUT_DIR / "predictions.csv",
    index=False
)

pd.DataFrame(history_rows).to_csv(
    OUTPUT_DIR / "training_history.csv",
    index=False
)

print("\n========== FINAL COMPARISON ==========")

print(
    pd.DataFrame(summary_rows)[
        [
            "model",
            "best_step",
            "mae",
            "rmse",
            "prediction_mean",
            "prediction_std",
            "prediction_max",
        ]
    ].to_string(index=False)
)

print("\nGroup MAE:")
print(pd.DataFrame(group_rows).pivot(
    index="count_group",
    columns="model",
    values="mae"
).to_string())

print("\nResults saved in:", OUTPUT_DIR)
print("Checkpoints saved in:", CHECKPOINT_DIR)
print("\nALL EXPERIMENTS COMPLETED.")
