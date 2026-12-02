from pathlib import Path
import random
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets.mtc_density_dataset import MTCDensityDataset
from models.mtc_cnn import (
    MTCDensityCNN,
    density_target_to_low_resolution,
    count_from_density
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
BATCH_SIZE = 2
TRAIN_BATCHES = 20
VAL_BATCHES = 10
LEARNING_RATE = 1e-4
DENSITY_WEIGHT = 5.0
COUNT_WEIGHT = 1.0

DEVICE = torch.device("cpu")

CHECKPOINT_DIR = Path("checkpoints/mtc_uav")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.set_num_threads(4)


# ============================================================
# DATASETS
# ============================================================

print("Loading datasets...")

train_dataset = MTCDensityDataset(split="train")
val_dataset = MTCDensityDataset(split="val")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=False,
    drop_last=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=False
)

print("Train patches:", len(train_dataset))
print("Validation patches:", len(val_dataset))


# ============================================================
# MODEL AND OPTIMIZER
# ============================================================

model = MTCDensityCNN().to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# TRAINING
# ============================================================

def train_one_batch(images, targets, counts):
    model.train()

    images = images.to(DEVICE)
    targets = targets.to(DEVICE)
    counts = counts.to(DEVICE)

    low_res_targets = density_target_to_low_resolution(
        targets
    )

    optimizer.zero_grad(set_to_none=True)

    predictions = model(images)

    predicted_counts = count_from_density(predictions)

    density_loss = F.mse_loss(
        predictions,
        low_res_targets
    ) * low_res_targets.shape[-2] * low_res_targets.shape[-1]

    count_loss = F.smooth_l1_loss(
        predicted_counts,
        counts
    )

    loss = (
        DENSITY_WEIGHT * density_loss
        + COUNT_WEIGHT * count_loss
    )

    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite training loss detected.")

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=5.0
    )

    optimizer.step()

    return (
        loss.item(),
        density_loss.item(),
        count_loss.item()
    )


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def evaluate(loader, max_batches):
    model.eval()

    absolute_errors = []
    squared_errors = []
    density_losses = []
    count_losses = []

    for batch_index, (images, targets, counts) in enumerate(loader):
        if batch_index >= max_batches:
            break

        images = images.to(DEVICE)
        targets = targets.to(DEVICE)
        counts = counts.to(DEVICE)

        low_res_targets = density_target_to_low_resolution(
            targets
        )

        predictions = model(images)

        predicted_counts = count_from_density(predictions)

        density_loss = F.mse_loss(
        predictions,
        low_res_targets
    ) * low_res_targets.shape[-2] * low_res_targets.shape[-1]

        count_loss = F.smooth_l1_loss(
            predicted_counts,
            counts
        )

        errors = predicted_counts - counts

        absolute_errors.extend(
            errors.abs().cpu().tolist()
        )

        squared_errors.extend(
            errors.pow(2).cpu().tolist()
        )

        density_losses.append(density_loss.item())
        count_losses.append(count_loss.item())

    if not absolute_errors:
        raise RuntimeError("Validation loader returned no batches.")

    mae = float(np.mean(absolute_errors))
    rmse = math.sqrt(float(np.mean(squared_errors)))

    return {
        "mae": mae,
        "rmse": rmse,
        "density_loss": float(np.mean(density_losses)),
        "count_loss": float(np.mean(count_losses)),
        "samples": len(absolute_errors)
    }


# ============================================================
# PILOT TRAINING LOOP
# ============================================================

print("\n========== MTC UAV TRAINING PILOT ==========")
print("Device:", DEVICE)
print("Batch size:", BATCH_SIZE)
print("Training batches:", TRAIN_BATCHES)
print("Validation batches:", VAL_BATCHES)
print("Learning rate:", LEARNING_RATE)

train_iterator = iter(train_loader)

for batch_index in range(TRAIN_BATCHES):
    try:
        images, targets, counts = next(train_iterator)
    except StopIteration:
        break

    loss, density_loss, count_loss = train_one_batch(
        images,
        targets,
        counts
    )

    print(
        f"Batch {batch_index + 1:02d}/{TRAIN_BATCHES} | "
        f"Loss: {loss:.6f} | "
        f"Density: {density_loss:.6f} | "
        f"Count: {count_loss:.6f}"
    )


# ============================================================
# VALIDATION
# ============================================================

print("\n========== VALIDATION ==========")

metrics = evaluate(val_loader, VAL_BATCHES)

print("Validation samples:", metrics["samples"])
print(f"MAE: {metrics['mae']:.4f} tassels")
print(f"RMSE: {metrics['rmse']:.4f} tassels")
print(f"Density loss: {metrics['density_loss']:.6f}")
print(f"Count loss: {metrics['count_loss']:.6f}")


# ============================================================
# SAVE CHECKPOINT
# ============================================================

checkpoint_path = CHECKPOINT_DIR / "mtc_cnn_pilot.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "config": {
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "density_weight": DENSITY_WEIGHT,
            "count_weight": COUNT_WEIGHT,
            "train_batches": TRAIN_BATCHES,
            "validation_batches": VAL_BATCHES
        }
    },
    checkpoint_path
)

print("\nCheckpoint saved:", checkpoint_path)
print("Pilot training completed.")
