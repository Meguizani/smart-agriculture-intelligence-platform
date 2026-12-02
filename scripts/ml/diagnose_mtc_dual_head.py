from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "scripts/ml"))
sys.path.insert(0, str(ROOT / "scripts/ml/models"))

from datasets.mtc_density_dataset import MTCDensityDataset
from mtc_dual_head import MTCDualHeadCNN

torch.set_num_threads(4)

device = torch.device("cpu")

train_ds = MTCDensityDataset(split="train")
val_ds = MTCDensityDataset(split="val")

train_indices = np.random.default_rng(43).choice(
    len(train_ds), 400, replace=False
).tolist()

val_indices = np.random.default_rng(42).choice(
    len(val_ds), 1000, replace=False
).tolist()

train_loader = DataLoader(
    Subset(train_ds, train_indices),
    batch_size=2,
    shuffle=False,
    num_workers=0,
)

val_loader = DataLoader(
    Subset(val_ds, val_indices),
    batch_size=2,
    shuffle=False,
    num_workers=0,
)

checkpoint_path = (
    ROOT / "checkpoints/mtc_uav/dual_head/dual_head_best.pth"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True,
)

model = MTCDualHeadCNN(
    initial_count=float(train_ds.manifest["point_count"].mean())
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])

print("\n===== CHECKPOINT =====")
print("Best step:", checkpoint["best_step"])
print("Best MAE:", checkpoint["best_mae"])

print("\n===== VALIDATION DISTRIBUTION =====")

model.eval()
predictions = []
targets = []

with torch.no_grad():
    for images, densities, counts in val_loader:
        density, count = model(images)
        predictions.extend(count.numpy().tolist())
        targets.extend(counts.numpy().tolist())

predictions = np.asarray(predictions)
targets = np.asarray(targets)

print("Target mean:", targets.mean())
print("Target std:", targets.std())
print("Prediction mean:", predictions.mean())
print("Prediction std:", predictions.std())
print("Prediction min:", predictions.min())
print("Prediction max:", predictions.max())
print("Pearson:", np.corrcoef(targets, predictions)[0, 1])

print("\n===== PREDICTION BY COUNT GROUP =====")

groups = pd.cut(
    targets,
    bins=[-1, 0, 2, 5, 10, 20],
    labels=["0", "1-2", "3-5", "6-10", "11-20"],
)

for group in groups.categories:
    mask = np.asarray(groups == group)

    if mask.any():
        print(
            group,
            "N=", mask.sum(),
            "Target mean=", round(targets[mask].mean(), 3),
            "Prediction mean=", round(predictions[mask].mean(), 3),
            "MAE=", round(
                np.abs(targets[mask] - predictions[mask]).mean(), 3
            ),
        )

print("\n===== GRADIENT DIAGNOSTIC =====")

model.train()
images, densities, counts = next(iter(train_loader))

density_target = F.avg_pool2d(densities, 4) * 16

density_prediction, count_prediction = model(images)

density_loss = (
    F.mse_loss(density_prediction, density_target) * 128 * 128
)

count_loss = F.smooth_l1_loss(count_prediction, counts)

for name, loss in [
    ("Density", density_loss),
    ("Count", count_loss),
]:
    model.zero_grad(set_to_none=True)
    loss.backward(retain_graph=True)

    total_norm = 0.0

    for parameter in model.parameters():
        if parameter.grad is not None:
            total_norm += parameter.grad.detach().norm(2).item() ** 2

    print(name, "loss:", loss.item())
    print(name, "gradient norm:", total_norm ** 0.5)

print("\n===== END DIAGNOSTIC =====")
