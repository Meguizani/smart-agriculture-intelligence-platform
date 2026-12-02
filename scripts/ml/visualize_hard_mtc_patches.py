
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

ROOT = Path.cwd()

IMAGE_DIR = (
    ROOT / "data/external/mtc_uav/"
    "maize_tassels_counting_uav_dataset/images"
)

MANIFEST_PATH = (
    ROOT / "data/processed/mtc_uav/patch_manifest.csv"
)

POINTS_PATH = (
    ROOT / "data/processed/mtc_uav/maize_tassel_points.csv"
)

PREDICTIONS_PATH = (
    ROOT / "reports/mtc_normalization/"
    "full_validation_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "reports/mtc_normalization/error_analysis"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Six difficult patches selected from CNN-BN top errors.
selected = [
    ("DJI_0727 (2).JPG", 3840, 768),
    ("DJI_0917 (2).JPG", 768, 2688),
    ("DJI_0612.JPG", 1536, 1536),
    ("DJI_0807 (2).JPG", 3072, 768),
    ("DJI_0701.JPG", 3072, 2688),
    ("DJI_0926.JPG", 0, 1152),
]

manifest = pd.read_csv(MANIFEST_PATH)
manifest = (
    manifest[manifest["split"] == "val"]
    .reset_index(drop=True)
)

points = pd.read_csv(POINTS_PATH)
predictions = pd.read_csv(PREDICTIONS_PATH)

fig, axes = plt.subplots(
    3, 2,
    figsize=(16, 20)
)

axes = axes.flatten()

for i, (filename, x0, y0) in enumerate(selected):

    row = manifest[
        (manifest["filename"] == filename) &
        (manifest["x0"] == x0) &
        (manifest["y0"] == y0)
    ]

    if len(row) != 1:
        raise ValueError(
            f"Patch not found or duplicated: {filename}, {x0}, {y0}"
        )

    validation_index = int(row.index[0])
    target_count = int(row.iloc[0]["point_count"])

    bn = predictions[
        (predictions["model"] == "CNN-BN") &
        (predictions["validation_index"] == validation_index)
    ]

    gn = predictions[
        (predictions["model"] == "CNN-GN") &
        (predictions["validation_index"] == validation_index)
    ]

    if len(bn) != 1 or len(gn) != 1:
        raise ValueError("Prediction missing or duplicated.")

    bn_prediction = float(bn.iloc[0]["predicted_count"])
    gn_prediction = float(gn.iloc[0]["predicted_count"])

    image_path = IMAGE_DIR / filename

    with Image.open(image_path) as img:
        image = img.convert("RGB")
        patch = image.crop(
            (x0, y0, x0 + 512, y0 + 512)
        )

    patch_points = points[
        (points["filename"] == filename) &
        (points["x"] >= x0) &
        (points["x"] < x0 + 512) &
        (points["y"] >= y0) &
        (points["y"] < y0 + 512)
    ].copy()

    patch_array = np.asarray(patch)

    ax = axes[i]
    ax.imshow(patch_array)

    local_x = patch_points["x"].to_numpy() - x0
    local_y = patch_points["y"].to_numpy() - y0

    ax.scatter(
        local_x,
        local_y,
        s=55,
        c="red",
        marker="x",
        linewidths=1.8
    )

    ax.set_title(
        f"{filename}\n"
        f"Patch: x={x0}, y={y0} | "
        f"Real={target_count} | "
        f"BN={bn_prediction:.2f} | "
        f"GN={gn_prediction:.2f}",
        fontsize=10
    )

    ax.axis("off")

plt.tight_layout()

output_path = OUTPUT_DIR / "six_hard_patches.png"

plt.savefig(
    output_path,
    dpi=160,
    bbox_inches="tight"
)

plt.close()

print("Six patches inspected:", len(selected))
print("Output:", output_path)
print("VISUAL INSPECTION COMPLETED.")
