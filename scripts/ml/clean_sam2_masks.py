from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from scipy import ndimage


ROOT = Path(__file__).resolve().parents[2]

MASK_DIR = (
    ROOT / "reports/ai_crop_intelligence/"
    "background_ablation/manual_masks"
)

OUTPUT_DIR = (
    ROOT / "reports/ai_crop_intelligence/"
    "background_ablation/automatic_cleaning"
)

CANDIDATE_DIR = OUTPUT_DIR / "candidate_masks"

CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)

# Conservative parameters
MIN_COMPONENT_AREA = 25
MAX_HOLE_AREA = 40

TARGETS = {
    "Gray_Leaf_Spot_01": (
        "Gray_Leaf_Spot", "image (280).JPG"
    ),
    "Healthy_01": (
        "Healthy", "image (117).jpg"
    ),
    "Northern_Leaf_Blight_01": (
        "Northern_Leaf_Blight", "image (152).JPG"
    ),
    "Northern_Leaf_Blight_03": (
        "Northern_Leaf_Blight", "image (775).JPG"
    ),
}

DATASET_DIR = ROOT / "data/processed/maize_disease/grouped_v1"

# 8-connectivity: diagonal neighboring pixels are connected.
STRUCTURE = np.ones((3, 3), dtype=np.uint8)


def remove_small_foreground(mask, min_area):
    """Remove only small disconnected white components."""

    labels, count = ndimage.label(
        mask,
        structure=STRUCTURE
    )

    sizes = np.bincount(labels.ravel())

    cleaned = mask.copy()
    removed_pixels = 0
    removed_components = 0

    for label_id in range(1, count + 1):
        area = int(sizes[label_id])

        if area < min_area:
            component = labels == label_id
            cleaned[component] = False

            removed_pixels += area
            removed_components += 1

    return cleaned, removed_pixels, removed_components


def fill_small_internal_holes(mask, max_area):
    """Fill small background components not connected to image borders."""

    background = ~mask

    labels, count = ndimage.label(
        background,
        structure=STRUCTURE
    )

    sizes = np.bincount(labels.ravel())

    border_labels = np.unique(
        np.concatenate([
            labels[0, :],
            labels[-1, :],
            labels[:, 0],
            labels[:, -1]
        ])
    )

    cleaned = mask.copy()
    filled_pixels = 0
    filled_holes = 0

    for label_id in range(1, count + 1):
        if label_id in border_labels:
            continue

        area = int(sizes[label_id])

        if area <= max_area:
            hole = labels == label_id
            cleaned[hole] = True

            filled_pixels += area
            filled_holes += 1

    return cleaned, filled_pixels, filled_holes


def clean_mask(mask):
    """Apply conservative component and hole filtering."""

    initial = mask.copy()

    cleaned, removed_pixels, removed_components = (
        remove_small_foreground(
            initial,
            MIN_COMPONENT_AREA
        )
    )

    cleaned, filled_pixels, filled_holes = (
        fill_small_internal_holes(
            cleaned,
            MAX_HOLE_AREA
        )
    )

    return (
        cleaned,
        removed_pixels,
        removed_components,
        filled_pixels,
        filled_holes
    )


def find_original_image(image_id, class_name, filename):
    matches = list(
        DATASET_DIR.glob(f"*/{class_name}/{filename}")
    )

    if len(matches) != 1:
        raise FileNotFoundError(
            f"{image_id}: expected one original image, "
            f"found {len(matches)}: {matches}"
        )

    return matches[0]


def main():
    records = []

    fig, axes = plt.subplots(
        len(TARGETS),
        4,
        figsize=(16, 18)
    )

    for i, (image_id, (class_name, filename)) in enumerate(
        TARGETS.items()
    ):

        print(f"\nProcessing: {image_id}")

        original_path = find_original_image(
            image_id,
            class_name,
            filename
        )

        original = np.array(
            Image.open(original_path).convert("RGB")
        )

        input_path = MASK_DIR / f"{image_id}_manual_mask.png"

        if not input_path.exists():
            raise FileNotFoundError(input_path)

        mask_image = Image.open(input_path).convert("L")
        original_mask = np.array(mask_image) > 127

        if original.shape[:2] != original_mask.shape:
            raise ValueError(
                f"Dimension mismatch: {image_id}"
            )

        (
            cleaned_mask,
            removed_pixels,
            removed_components,
            filled_pixels,
            filled_holes
        ) = clean_mask(original_mask)

        # Save as a separate candidate; never overwrite input.
        output_path = (
            CANDIDATE_DIR /
            f"{image_id}_cleaned_candidate.png"
        )

        Image.fromarray(
            cleaned_mask.astype(np.uint8) * 255
        ).save(output_path)

        original_ratio = float(original_mask.mean() * 100)
        cleaned_ratio = float(cleaned_mask.mean() * 100)

        difference_ratio = float(
            np.mean(original_mask != cleaned_mask) * 100
        )

        records.append({
            "image_id": image_id,
            "original_foreground_pct": original_ratio,
            "cleaned_foreground_pct": cleaned_ratio,
            "difference_pct": difference_ratio,
            "removed_components": removed_components,
            "removed_pixels": removed_pixels,
            "filled_holes": filled_holes,
            "filled_pixels": filled_pixels,
            "input_mask": str(input_path.relative_to(ROOT)),
            "candidate_mask": str(output_path.relative_to(ROOT)),
        })

        overlay = original.astype(np.float32).copy()

        overlay[cleaned_mask] = (
            0.55 * overlay[cleaned_mask]
            + 0.45 * np.array([255, 0, 0])
        )

        overlay = np.clip(
            overlay, 0, 255
        ).astype(np.uint8)

        axes[i, 0].imshow(original)
        axes[i, 0].set_title(f"{image_id}\nOriginal")

        axes[i, 1].imshow(
            original_mask, cmap="gray", vmin=0, vmax=1
        )
        axes[i, 1].set_title("Input mask")

        axes[i, 2].imshow(
            cleaned_mask, cmap="gray", vmin=0, vmax=1
        )
        axes[i, 2].set_title(
            f"Cleaned candidate\n"
            f"Foreground: {cleaned_ratio:.1f}%"
        )

        axes[i, 3].imshow(overlay)
        axes[i, 3].set_title("Cleaned overlay")

        for ax in axes[i]:
            ax.axis("off")

        print(f"  Original foreground: {original_ratio:.2f}%")
        print(f"  Cleaned foreground:  {cleaned_ratio:.2f}%")
        print(f"  Changed pixels:      {difference_ratio:.3f}%")
        print(f"  Removed components:  {removed_components}")
        print(f"  Filled holes:        {filled_holes}")
        print(f"  Saved: {output_path}")

    plt.tight_layout()

    review_path = OUTPUT_DIR / "automatic_cleaning_review.png"

    plt.savefig(
        review_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    metrics_path = OUTPUT_DIR / "cleaning_metrics.csv"

    pd.DataFrame(records).to_csv(
        metrics_path,
        index=False
    )

    print("\n" + "=" * 55)
    print("AUTOMATIC CLEANING COMPLETED")
    print("=" * 55)
    print(f"Review: {review_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Candidates: {CANDIDATE_DIR}")


if __name__ == "__main__":
    main()
