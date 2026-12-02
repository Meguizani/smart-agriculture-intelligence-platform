from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

REVIEW = (
    ROOT / "reports/ai_crop_intelligence/"
    "background_ablation/sam2_12_images/review"
)

MASKS = (
    ROOT / "reports/ai_crop_intelligence/"
    "background_ablation/manual_masks"
)

OUTPUT = MASKS / "manual_masks_visual_review.png"

MANIFEST = REVIEW / "selected_masks.csv"
VALIDATION = REVIEW / "manual_mask_validation.csv"

TARGETS = [
    "Gray_Leaf_Spot_01",
    "Healthy_01",
    "Northern_Leaf_Blight_01",
    "Northern_Leaf_Blight_03",
]

# Read manifests
selected = pd.read_csv(MANIFEST)
validation = pd.read_csv(VALIDATION)

# Find original dataset images
DATASET = ROOT / "data/processed/maize_disease/grouped_v1"

fig, axes = plt.subplots(4, 3, figsize=(15, 17))

for i, image_id in enumerate(TARGETS):

    selected_row = selected[
        selected["image_id"] == image_id
    ]

    validation_row = validation[
        validation["image_id"] == image_id
    ]

    if selected_row.empty or validation_row.empty:
        raise ValueError(f"Image absente du manifeste : {image_id}")

    class_name = selected_row.iloc[0]["class"]

    # Find original image using its class and filename
    filename = None

    # Recover filename from the selected SAM2 manifest context
    # by matching the source dataset split.
    for split in ["train", "val", "test"]:
        class_dir = DATASET / split / class_name

        if class_dir.exists():
            candidates = list(class_dir.glob("*"))

            # Use the selected image index from the known pilot mapping
            # only after checking candidate filenames below.
            if candidates:
                pass

    # Explicit mapping recovered from the SAM2 pilot
    original_files = {
        "Gray_Leaf_Spot_01": ("Gray_Leaf_Spot", "image (280).JPG"),
        "Healthy_01": ("Healthy", "image (117).jpg"),
        "Northern_Leaf_Blight_01": (
            "Northern_Leaf_Blight", "image (152).JPG"
        ),
        "Northern_Leaf_Blight_03": (
            "Northern_Leaf_Blight", "image (775).JPG"
        ),
    }

    folder, filename = original_files[image_id]

    matches = list(DATASET.glob(f"*/{folder}/{filename}"))

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Image originale introuvable ou ambiguë : {image_id}: {matches}"
        )

    original_path = matches[0]

    original = np.array(
        Image.open(original_path).convert("RGB")
    )

    mask_path = MASKS / f"{image_id}_manual_mask.png"

    mask = np.array(
        Image.open(mask_path).convert("L")
    ) > 127

    if original.shape[:2] != mask.shape:
        raise ValueError(f"Dimensions incompatibles : {image_id}")

    overlay = original.astype(np.float32).copy()

    overlay[mask] = (
        0.55 * overlay[mask]
        + 0.45 * np.array([255, 0, 0])
    )

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    axes[i, 0].imshow(original)
    axes[i, 0].set_title(f"{image_id} - Original")

    axes[i, 1].imshow(mask, cmap="gray")
    axes[i, 1].set_title("Manual binary mask")

    axes[i, 2].imshow(overlay)
    axes[i, 2].set_title("Overlay")

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()
plt.savefig(OUTPUT, dpi=160, bbox_inches="tight")

print(f"\nVisual review generated: {OUTPUT}")
print("Images reviewed:", len(TARGETS))
