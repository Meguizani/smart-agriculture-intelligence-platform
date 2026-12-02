from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image


ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "data/processed/maize_disease/grouped_v1"

MASK_DIR = (
    ROOT / "reports/ai_crop_intelligence/"
    "background_ablation/final_masks_candidate"
)

OUTPUT = (
    ROOT / "reports/ai_crop_intelligence/"
    "background_ablation/ablation_dataset"
)

CONDITIONS = ["original", "leaf_only", "background_only"]

# ImageNet mean converted to RGB pixel values
NEUTRAL_RGB = np.array([124, 116, 104], dtype=np.uint8)

SAMPLES = {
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


def locate_original(class_name, filename):
    matches = list(
        DATASET.glob(f"*/{class_name}/{filename}")
    )

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one image, found {len(matches)}: {matches}"
        )

    return matches[0]


def main():
    records = []

    for image_id, (class_name, filename) in SAMPLES.items():

        print(f"\nProcessing {image_id}")

        image_path = locate_original(class_name, filename)

        image = np.array(
            Image.open(image_path).convert("RGB")
        )

        mask_path = MASK_DIR / f"{image_id}_mask.png"

        mask = np.array(
            Image.open(mask_path).convert("L")
        ) > 127

        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"Dimension mismatch for {image_id}"
            )

        # Neutral background image
        neutral = np.empty_like(image)
        neutral[:] = NEUTRAL_RGB

        # Original image
        original = image.copy()

        # Keep leaf, replace background
        leaf_only = neutral.copy()
        leaf_only[mask] = image[mask]

        # Keep background, replace leaf
        background_only = image.copy()
        background_only[mask] = NEUTRAL_RGB

        variants = {
            "original": original,
            "leaf_only": leaf_only,
            "background_only": background_only,
        }

        for condition, array in variants.items():

            output_dir = OUTPUT / condition / class_name
            output_dir.mkdir(parents=True, exist_ok=True)

            output_path = output_dir / f"{image_id}.png"

            Image.fromarray(array).save(output_path)

            records.append({
                "image_id": image_id,
                "class": class_name,
                "condition": condition,
                "image_path": str(output_path.relative_to(ROOT)),
                "mask_path": str(mask_path.relative_to(ROOT)),
                "foreground_ratio": float(mask.mean()),
                "neutral_rgb": str(tuple(NEUTRAL_RGB.tolist())),
            })

            print(f"  {condition}: {output_path}")

    manifest = OUTPUT / "ablation_manifest.csv"
    OUTPUT.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(records)
    df.to_csv(manifest, index=False)

    print("\n" + "=" * 55)
    print("BACKGROUND ABLATION DATASET GENERATED")
    print("=" * 55)
    print("Images:", len(df))
    print("Conditions:", df["condition"].nunique())
    print("Manifest:", manifest)
    print(df.groupby("condition").size())


if __name__ == "__main__":
    main()
