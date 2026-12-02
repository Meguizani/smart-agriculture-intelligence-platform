from pathlib import Path
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("data/processed/maize_disease/raw")
OUTPUT = Path("reports/data_analysis")
OUTPUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SAMPLES_PER_CLASS = 5
ITERATIONS = 5
random.seed(RANDOM_STATE)


def segment_leaf(image):
    height, width = image.shape[:2]

    # Initialize GrabCut with a rectangle around the image
    margin_x = max(2, int(width * 0.05))
    margin_y = max(2, int(height * 0.05))

    rect = (
        margin_x,
        margin_y,
        width - 2 * margin_x,
        height - 2 * margin_y
    )

    mask = np.zeros((height, width), np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(
            image,
            mask,
            rect,
            bg_model,
            fg_model,
            ITERATIONS,
            cv2.GC_INIT_WITH_RECT
        )

        # Definite and probable foreground
        foreground = np.where(
            (mask == cv2.GC_FGD) |
            (mask == cv2.GC_PR_FGD),
            1,
            0
        ).astype(np.uint8)

        return foreground

    except cv2.error as error:
        print("GrabCut error:", error)
        return np.zeros((height, width), dtype=np.uint8)


classes = sorted([
    p for p in ROOT.iterdir()
    if p.is_dir() and p.name.startswith("Corn___")
])

fig, axes = plt.subplots(
    len(classes) * SAMPLES_PER_CLASS,
    3,
    figsize=(12, 24)
)

results = []

for class_index, class_dir in enumerate(classes):
    images = [
        p for p in class_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    selected = random.sample(
        images,
        min(SAMPLES_PER_CLASS, len(images))
    )

    for sample_index, path in enumerate(selected):
        row = class_index * SAMPLES_PER_CLASS + sample_index

        image = cv2.imread(str(path))

        if image is None:
            print("Cannot read:", path)
            continue

        mask = segment_leaf(image)

        # Apply the mask to the original image
        segmented = image.copy()
        segmented[mask == 0] = 255

        # Convert BGR to RGB for Matplotlib
        original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask_rgb = mask * 255
        segmented_rgb = cv2.cvtColor(
            segmented, cv2.COLOR_BGR2RGB
        )

        axes[row, 0].imshow(original_rgb)
        axes[row, 1].imshow(mask_rgb, cmap="gray", vmin=0, vmax=255)
        axes[row, 2].imshow(segmented_rgb)

        if sample_index == 0:
            axes[row, 0].set_title(
                class_dir.name.replace("Corn___", ""),
                fontsize=9
            )
            axes[row, 1].set_title("Segmentation Mask")
            axes[row, 2].set_title("Segmented Image")

        axes[row, 0].set_ylabel(path.name, fontsize=7)

        for ax in axes[row]:
            ax.axis("off")

        foreground_ratio = mask.mean() * 100

        results.append({
            "image": str(path),
            "class": class_dir.name,
            "foreground_pct": foreground_ratio
        })

        print(
            f"{path.name}: "
            f"foreground={foreground_ratio:.2f}%"
        )

plt.suptitle(
    "SAIP - GrabCut Leaf Segmentation Experiment",
    fontsize=14
)

plt.tight_layout()

output_file = OUTPUT / "segmentation_experiment.png"

plt.savefig(
    output_file,
    dpi=140,
    bbox_inches="tight"
)

plt.close()

# Save quantitative results
import pandas as pd

pd.DataFrame(results).to_csv(
    OUTPUT / "segmentation_results.csv",
    index=False
)

print("\nSegmentation experiment completed.")
print("Images processed:", len(results))
print("Comparison:", output_file)
print("Statistics:", OUTPUT / "segmentation_results.csv")
