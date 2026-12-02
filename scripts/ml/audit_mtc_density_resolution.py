import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, str(Path.cwd() / "scripts" / "ml"))

from datasets.mtc_density_dataset import MTCDensityDataset

PATCHES = [
    ("DJI_0777 (2).JPG", "x3072_y3136"),
    ("DJI_0108 (2).JPG", "x3072_y2688"),
    ("DJI_0073 (2).JPG", "x2688_y1920"),
    ("DJI_0472.JPG", "x1920_y0"),
    ("DJI_0352.JPG", "x768_y768"),
    ("DJI_0607.JPG", "x0_y0"),
    ("DJI_0592.JPG", "x2688_y3072"),
    ("DJI_0627.JPG", "x3456_y2688"),
]

dataset = MTCDensityDataset(split="train")

print("\n========== DENSITY RESOLUTION AUDIT ==========")

for filename, patch_id in PATCHES:

    matches = dataset.manifest[
        (dataset.manifest["filename"] == filename)
        & (dataset.manifest["patch_id"] == patch_id)
    ]

    index = int(matches.index[0])

    image, density, count = dataset[index]

    low_density = F.avg_pool2d(
        density.unsqueeze(0), 4
    ) * 16

    original_sum = density.sum().item()
    reduced_sum = low_density.sum().item()

    print(f"\nPatch: {filename} | {patch_id}")
    print("Real count:", count.item())
    print("Original density:", density.shape)
    print("Reduced density:", low_density.shape)
    print("Original sum:", original_sum)
    print("Reduced sum:", reduced_sum)
    print("Original max:", density.max().item())
    print("Reduced max:", low_density.max().item())
    print("Reduced nonzero pixels:", torch.count_nonzero(low_density).item())
    print("Mass error:", abs(original_sum - reduced_sum))

print("\nAudit completed.")
