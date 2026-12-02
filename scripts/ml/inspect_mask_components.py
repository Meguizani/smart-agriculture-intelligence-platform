from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from scipy import ndimage


ROOT = Path(__file__).resolve().parents[2]

MASK_DIR = (
    ROOT / "reports/ai_crop_intelligence/"
    "background_ablation/automatic_cleaning/candidate_masks"
)

OUTPUT_DIR = (
    ROOT / "reports/ai_crop_intelligence/"
    "background_ablation/automatic_cleaning"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STRUCTURE = np.ones((3, 3), dtype=np.uint8)

files = sorted(MASK_DIR.glob("*_cleaned_candidate.png"))

records = []

fig, axes = plt.subplots(
    len(files), 2,
    figsize=(12, 5 * len(files))
)

for i, path in enumerate(files):

    mask = np.array(
        Image.open(path).convert("L")
    ) > 127

    labels, count = ndimage.label(
        mask,
        structure=STRUCTURE
    )

    objects = ndimage.find_objects(labels)

    sizes = np.bincount(labels.ravel())

    # Largest component
    largest_id = 1 + np.argmax(sizes[1:])

    # Display each component with a different label color
    axes[i, 0].imshow(labels, cmap="nipy_spectral")
    axes[i, 0].set_title(path.stem)

    # Display the main component separately
    main_mask = labels == largest_id

    axes[i, 1].imshow(main_mask, cmap="gray")
    axes[i, 1].set_title("Largest component")

    for ax in axes[i]:
        ax.axis("off")

    for label_id in range(1, count + 1):

        size = int(sizes[label_id])

        if size == 0:
            continue

        y_slice, x_slice = objects[label_id - 1]

        y_center = (
            y_slice.start + y_slice.stop - 1
        ) / 2

        x_center = (
            x_slice.start + x_slice.stop - 1
        ) / 2

        records.append({
            "image_id": path.stem,
            "component_id": label_id,
            "pixels": size,
            "percentage_of_foreground": (
                size / mask.sum() * 100
            ),
            "x_center": round(x_center, 1),
            "y_center": round(y_center, 1),
            "bbox_width": x_slice.stop - x_slice.start,
            "bbox_height": y_slice.stop - y_slice.start,
            "is_largest": label_id == largest_id
        })

plt.tight_layout()

review_path = OUTPUT_DIR / "component_visual_review.png"

plt.savefig(
    review_path,
    dpi=160,
    bbox_inches="tight"
)

plt.close(fig)

df = pd.DataFrame(records)

csv_path = OUTPUT_DIR / "component_details.csv"

df = df.sort_values(
    ["image_id", "pixels"],
    ascending=[True, False]
)

df.to_csv(csv_path, index=False)

print("\nCOMPONENT DETAILS")
print(df.to_string(index=False))

print("\nSaved visual review:", review_path)
print("Saved component data:", csv_path)
