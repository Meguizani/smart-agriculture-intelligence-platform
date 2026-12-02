from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path.cwd()

IMAGE_DIR = ROOT / "data/external/mtc_uav/maize_tassels_counting_uav_dataset/images"
AUDIT_DIR = ROOT / "reports/mtc_sampling/audit_50"
OUTPUT_DIR = AUDIT_DIR / "suspect_patches"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sample = pd.read_csv(AUDIT_DIR / "sampled_patches.csv")
points = pd.read_csv("data/processed/mtc_uav/maize_tassel_points.csv")

# Numéros des patches classées B pendant l'inspection visuelle
suspect_numbers = [2, 4, 8, 12, 16, 17, 18, 23, 26, 33, 37, 49]

for number in suspect_numbers:
    row = sample.iloc[number - 1]

    filename = row["filename"]
    x0 = int(row["x0"])
    y0 = int(row["y0"])

    image = Image.open(IMAGE_DIR / filename).convert("RGB")

    # Zone de contexte autour de la patch
    cx0 = max(0, x0 - 256)
    cy0 = max(0, y0 - 256)
    cx1 = min(image.width, x0 + 768)
    cy1 = min(image.height, y0 + 768)

    context = image.crop((cx0, cy0, cx1, cy1))
    patch = image.crop((x0, y0, x0 + 512, y0 + 512))

    # Annotations présentes dans la zone de contexte
    image_points = points[points["filename"] == filename]
    local = image_points[
        (image_points["x"] >= cx0) &
        (image_points["x"] < cx1) &
        (image_points["y"] >= cy0) &
        (image_points["y"] < cy1)
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    axes[0].imshow(patch)
    axes[0].set_title(f"Patch #{number} — 512 × 512 — 0 annotation")
    axes[0].axis("off")

    axes[1].imshow(context)

    rect = Rectangle(
        (x0 - cx0, y0 - cy0),
        512, 512,
        fill=False,
        edgecolor="red",
        linewidth=2
    )
    axes[1].add_patch(rect)

    if not local.empty:
        axes[1].scatter(
            local["x"] - cx0,
            local["y"] - cy0,
            s=35,
            c="yellow",
            edgecolors="red"
        )

    axes[1].set_title(
        f"Contexte original — {filename}\n"
        f"Annotations visibles dans le contexte : {len(local)}"
    )
    axes[1].axis("off")

    plt.tight_layout()

    output = OUTPUT_DIR / f"suspect_{number:02d}.png"
    plt.savefig(output, dpi=200, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output}")

print("\nAudit des 12 patches terminé.")
