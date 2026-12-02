from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "scripts/ml"))
sys.path.insert(0, str(ROOT / "scripts/ml/models"))

from datasets.mtc_density_dataset import MTCDensityDataset
from mtc_dual_head import MTCDualHeadCNN

torch.set_num_threads(4)

DEVICE = torch.device("cpu")

# Reproduce the original training candidate subset
SEED = 42
train_indices = np.random.default_rng(SEED + 1).choice(
    28000, 400, replace=False
).tolist()

dataset = MTCDensityDataset(split="train")

# Use a fixed batch of two patches
samples = [
    dataset[int(train_indices[0])],
    dataset[int(train_indices[1])]
]

images = torch.stack([s[0] for s in samples]).to(DEVICE)
densities = torch.stack([s[1] for s in samples]).to(DEVICE)
counts = torch.stack([s[2] for s in samples]).to(DEVICE)

checkpoint_path = (
    ROOT / "checkpoints/mtc_uav/dual_head_sampling/dual_random.pth"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=True
)

model = MTCDualHeadCNN().to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.train()

predicted_density, predicted_count = model(images)

density_targets = F.avg_pool2d(densities, 4) * 16.0

density_loss = (
    F.mse_loss(predicted_density, density_targets)
    * (128 * 128)
)

density_integrated_count = predicted_density.sum(
    dim=(1, 2, 3)
)

count_consistency_loss = F.smooth_l1_loss(
    density_integrated_count,
    counts
)

# Compare gradients separately
parameter_groups = {
    "encoder": list(model.encoder1.parameters())
        + list(model.encoder2.parameters())
        + list(model.encoder3.parameters()),

    "density_head": list(model.density_head.parameters()),

    "count_head": list(model.count_head.parameters())
}

losses = {
    "density_loss": density_loss,
    "count_consistency_loss": count_consistency_loss
}

print("\n===== BATCH INFORMATION =====")
print("True counts:", counts.tolist())
print("Density-integrated counts:",
      density_integrated_count.detach().tolist())
print("Independent count head:",
      predicted_count.detach().tolist())

print("\n===== LOSS VALUES =====")
print("Density loss:", density_loss.item())
print("Count consistency loss:", count_consistency_loss.item())

print("\n===== GRADIENT NORMS =====")

for loss_name, loss in losses.items():

    print(f"\n{loss_name.upper()}")

    for group_name, parameters in parameter_groups.items():

        gradients = torch.autograd.grad(
            loss,
            parameters,
            retain_graph=True,
            allow_unused=True
        )

        squared_norm = 0.0

        for grad in gradients:
            if grad is not None:
                squared_norm += grad.detach().pow(2).sum().item()

        norm = squared_norm ** 0.5

        print(f"{group_name}: {norm:.6f}")

print("\nGradient diagnostic completed.")
