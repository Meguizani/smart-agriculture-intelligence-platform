from pathlib import Path
import sys
import random
import copy

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts" / "ml"))

from datasets.mtc_density_dataset import MTCDensityDataset
from models.mtc_cnn import MTCDensityCNN, count_from_density

SEED = 42
BATCH_SIZE = 8
CALIBRATION_SAMPLES = 1600
VAL_SAMPLES = 1000
NUM_THREADS = 4

DEVICE = torch.device("cpu")

CHECKPOINT = ROOT / "checkpoints/mtc_uav/sampling/balanced.pth"
OUTPUT = ROOT / "checkpoints/mtc_uav/sampling/balanced_recalibrated.pth"

torch.set_num_threads(NUM_THREADS)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def evaluate(model, loader):
    model.eval()

    targets = []
    predictions = []

    with torch.no_grad():
        for images, densities, counts in loader:
            output = model(images.to(DEVICE))
            predicted_counts = count_from_density(output)

            targets.extend(counts.numpy().tolist())
            predictions.extend(predicted_counts.cpu().numpy().tolist())

    targets = np.asarray(targets)
    predictions = np.asarray(predictions)

    errors = predictions - targets

    return {
        "mae": np.mean(np.abs(errors)),
        "rmse": np.sqrt(np.mean(errors ** 2)),
        "mean": predictions.mean(),
        "std": predictions.std(),
        "maximum": predictions.max(),
        "over20": np.sum(predictions > 20),
        "over50": np.sum(predictions > 50),
    }


print("\n========== LOADING DATA ==========")

train_dataset = MTCDensityDataset(split="train")
val_dataset = MTCDensityDataset(split="val")

rng = np.random.default_rng(SEED)

calibration_indices = rng.choice(
    len(train_dataset),
    size=CALIBRATION_SAMPLES,
    replace=False
).tolist()

validation_indices = rng.choice(
    len(val_dataset),
    size=VAL_SAMPLES,
    replace=False
).tolist()

calibration_loader = DataLoader(
    Subset(train_dataset, calibration_indices),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

validation_loader = DataLoader(
    Subset(val_dataset, validation_indices),
    batch_size=2,
    shuffle=False,
    num_workers=0
)

print("Calibration patches:", CALIBRATION_SAMPLES)
print("Validation patches:", VAL_SAMPLES)


print("\n========== LOADING CHECKPOINT ==========")

model = MTCDensityCNN().to(DEVICE)

state = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state)

original_weights = {
    key: value.clone()
    for key, value in model.state_dict().items()
    if not key.endswith("running_mean")
    and not key.endswith("running_var")
    and not key.endswith("num_batches_tracked")
}

before = evaluate(model, validation_loader)

print("\nBEFORE RECALIBRATION")
for key, value in before.items():
    print(f"{key:10s}: {value:.6f}")


print("\n========== RESETTING BATCHNORM ==========")

bn_layers = [
    module
    for module in model.modules()
    if isinstance(module, torch.nn.BatchNorm2d)
]

for bn in bn_layers:
    bn.reset_running_stats()
    bn.momentum = None

print("BatchNorm layers:", len(bn_layers))


print("\n========== CALIBRATING ==========")

model.train()

with torch.no_grad():
    for step, (images, densities, counts) in enumerate(
        calibration_loader,
        start=1
    ):
        model(images.to(DEVICE))

        if step % 50 == 0:
            print(
                f"Calibration batch "
                f"{step}/{len(calibration_loader)}"
            )

model.eval()


print("\n========== CHECKING WEIGHTS ==========")

new_state = model.state_dict()

changed = []

for key, old_value in original_weights.items():
    if not torch.equal(old_value, new_state[key]):
        changed.append(key)

if changed:
    raise RuntimeError(
        "Unexpected changes to learned parameters: "
        + ", ".join(changed)
    )

print("OK: learned weights were not modified.")


print("\n========== AFTER RECALIBRATION ==========")

after = evaluate(model, validation_loader)

for key, value in after.items():
    print(f"{key:10s}: {value:.6f}")


torch.save(model.state_dict(), OUTPUT)

print("\nCheckpoint saved:", OUTPUT)
print("\n========== RECALIBRATION COMPLETED ==========")
