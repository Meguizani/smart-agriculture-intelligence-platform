from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from PIL import Image

ROOT = Path.cwd()

IMAGE_DIR = (
    ROOT /
    "data/external/mtc_uav/"
    "maize_tassels_counting_uav_dataset/images"
)

OUTPUT_DIR = ROOT / "reports/mtc_sampling/highres_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

points = pd.read_csv(
    "data/processed/mtc_uav/maize_tassel_points.csv"
)

patches = [
    ("DJI_0493 (2).JPG", 4224, 3072, 0),
    ("DJI_0373 (2).JPG", 2688, 768, 1),
    ("DJI_0437.JPG", 3840, 384, 6),
    ("DJI_0727 (2).JPG", 768, 2304, 3),
]

for filename, x0, y0, count in patches:

    image = Image.open(
        IMAGE_DIR / filename
    ).convert("RGB")

    # Context window: 1024 x 1024 around the patch.
    cx0 = max(0, x0 - 256)
    cy0 = max(0, y0 - 256)
    cx1 = min(image.width, x0 + 768)
    cy1 = min(image.height, y0 + 768)

    context = image.crop((cx0, cy0, cx1, cy1))

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # Original patch.
    patch = image.crop((x0, y0, x0 + 512, y0 + 512))
    axes[0].imshow(patch)
    axes[0].set_title(
        f"512x512 patch | Annotated count: {count}"
    )

    # Context with patch boundary.
    axes[1].imshow(context)

    rect = Rectangle(
        (x0 - cx0, y0 - cy0),
        512,
        512,
        fill=False,
        edgecolor="red",
        linewidth=2
    )
    axes[1].add_patch(rect)

    axes[1].set_title(
        f"Original context | {filename}"
    )

    # Overlay annotations in the context.
    image_points = points[
        points["filename"] == filename
    ]

    local = image_points[
        (image_points["x"] >= cx0) &
        (image_points["x"] < cx1) &
        (image_points["y"] >= cy0) &
        (image_points["y"] < cy1)
    ]

    if len(local):
        axes[1].scatter(
            local["x"] - cx0,
            local["y"] - cy0,
            s=35,
            c="yellow",
            edgecolors="red"
        )

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    output = OUTPUT_DIR / (
        filename.replace(" ", "_").replace(".JPG", "")
        + "_audit.png"
    )

    plt.savefig(output, dpi=200, bbox_inches="tight")
    plt.close()

    print("Saved:", output)

print("\nHigh-resolution audit completed.")
