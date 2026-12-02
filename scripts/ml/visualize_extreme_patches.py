import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, "scripts/ml")

from datasets.mtc_density_dataset import MTCDensityDataset

ROOT = Path.cwd()

dataset = MTCDensityDataset(split="val")

rng = np.random.default_rng(42)
validation_indices = rng.choice(
    len(dataset),
    size=1000,
    replace=False
).tolist()

positions = [85, 621, 724, 938]

fig, axes = plt.subplots(
    len(positions), 3,
    figsize=(16, 19)
)

for row_index, position in enumerate(positions):

    dataset_index = validation_indices[position]
    metadata = dataset.manifest.iloc[dataset_index]

    filename = metadata["filename"]
    x0 = int(metadata["x0"])
    y0 = int(metadata["y0"])
    width = int(metadata["width"])
    height = int(metadata["height"])
    true_count = int(metadata["point_count"])

    image_path = (
        dataset.root / "images" / filename
    )

    with dataset._get_image(filename) as image:
        patch = image.crop(
            (x0, y0, x0 + width, y0 + height)
        ).copy()

    image_array = np.asarray(patch)

    # Retrieve annotations belonging to this patch.
    points = dataset.points_by_image.get(
        filename,
        np.empty((0, 2), dtype=np.float32)
    )

    mask = (
        (points[:, 0] >= x0) &
        (points[:, 0] < x0 + width) &
        (points[:, 1] >= y0) &
        (points[:, 1] < y0 + height)
    )

    local_points = points[mask].copy()
    local_points[:, 0] -= x0
    local_points[:, 1] -= y0

    # Retrieve dynamically generated density target.
    image_tensor, density_tensor, count_tensor = dataset[
        dataset_index
    ]

    density = density_tensor.squeeze(0).numpy()

    print(
        f"{position}: {filename} | "
        f"Annotations={len(local_points)} | "
        f"Dataset count={count_tensor.item():.0f} | "
        f"Density sum={density.sum():.4f}"
    )

    # Original patch.
    axes[row_index, 0].imshow(image_array)
    axes[row_index, 0].set_title(
        f"Original patch | {filename}\n"
        f"True count: {true_count}"
    )

    # Original patch with annotations.
    axes[row_index, 1].imshow(image_array)

    if len(local_points):
        axes[row_index, 1].scatter(
            local_points[:, 0],
            local_points[:, 1],
            s=35,
            c="red",
            marker="x",
            linewidths=1.5
        )

    axes[row_index, 1].set_title(
        f"Annotations | {len(local_points)} points"
    )

    # Density target.
    axes[row_index, 2].imshow(
        density,
        cmap="hot",
        interpolation="nearest"
    )

    axes[row_index, 2].set_title(
        f"Density map | Sum={density.sum():.2f}"
    )

    for ax in axes[row_index]:
        ax.axis("off")

plt.tight_layout()

output = (
    ROOT /
    "reports/mtc_sampling/extreme_patches_inspection.png"
)

output.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output,
    dpi=180,
    bbox_inches="tight"
)

plt.close()

print("\nInspection saved:", output)
