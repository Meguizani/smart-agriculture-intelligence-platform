import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

OUTPUT = Path("reports/mtc_overfit")
OUTPUT.mkdir(parents=True, exist_ok=True)

dataset = MTCDensityDataset(split="train")

fig, axes = plt.subplots(
    nrows=8,
    ncols=3,
    figsize=(15, 34)
)

for i, (filename, patch_id) in enumerate(PATCHES):

    matches = dataset.manifest[
        (dataset.manifest["filename"] == filename)
        & (dataset.manifest["patch_id"] == patch_id)
    ]

    if len(matches) != 1:
        raise RuntimeError(f"Patch not found: {filename}, {patch_id}")

    row = matches.iloc[0]

    x0 = int(row["x0"])
    y0 = int(row["y0"])

    image, density, count = dataset[
        int(matches.index[0])
    ]

    image_np = image.permute(1, 2, 0).numpy()
    density_np = density.squeeze(0).numpy()

    points = dataset.points_by_image[filename]

    mask = (
        (points[:, 0] >= x0)
        & (points[:, 0] < x0 + 512)
        & (points[:, 1] >= y0)
        & (points[:, 1] < y0 + 512)
    )

    local_points = points[mask] - np.array([x0, y0])

    # 1. Original image
    ax = axes[i, 0]
    ax.imshow(image_np)
    ax.set_title(
        f"{filename}\n{patch_id} | Count={int(count.item())}"
    )
    ax.axis("off")

    # 2. Image with annotation points
    ax = axes[i, 1]
    ax.imshow(image_np)

    if len(local_points) > 0:
        ax.scatter(
            local_points[:, 0],
            local_points[:, 1],
            s=18,
            facecolors="none",
            edgecolors="red",
            linewidths=0.8
        )

    ax.set_title(f"Annotation points: {len(local_points)}")
    ax.axis("off")

    # 3. Density map
    ax = axes[i, 2]
    im = ax.imshow(density_np, cmap="inferno")
    ax.set_title(
        f"Density map | Sum={density_np.sum():.2f}"
    )
    ax.axis("off")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    print(
        f"{filename:22s} | "
        f"{patch_id:12s} | "
        f"Points={len(local_points):2d} | "
        f"Density sum={density_np.sum():.4f}"
    )

fig.suptitle(
    "MTC UAV - Visual inspection of 8 overfit patches",
    fontsize=18,
    y=0.998
)

plt.tight_layout(rect=[0, 0, 1, 0.995])

output_path = OUTPUT / "overfit8_visual_inspection.png"

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("\nVisualization saved:", output_path)
