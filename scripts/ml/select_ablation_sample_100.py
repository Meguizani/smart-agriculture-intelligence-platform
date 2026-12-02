from pathlib import Path
import json
import random

import pandas as pd
from PIL import Image, ImageDraw

SEED = 42
SAMPLE_PER_CLASS = 25

DATASET = Path("data/processed/maize_disease/grouped_v1/test")
OUTPUT = Path("reports/ai_crop_intelligence/background_ablation_100")

CLASSES = [
    "Common_Rust",
    "Gray_Leaf_Spot",
    "Healthy",
    "Northern_Leaf_Blight",
]

EXTENSIONS = {".jpg", ".jpeg", ".png"}


def main():
    random.seed(SEED)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    records = []

    for class_name in CLASSES:
        class_dir = DATASET / class_name

        images = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )

        if len(images) < SAMPLE_PER_CLASS:
            raise RuntimeError(
                f"Not enough images for {class_name}: {len(images)}"
            )

        selected = random.sample(images, SAMPLE_PER_CLASS)

        for image_path in sorted(selected):
            records.append({
                "image_id": f"{class_name}__{image_path.stem}",
                "class": class_name,
                "image_path": str(image_path),
                "filename": image_path.name,
            })

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT / "sample_100_manifest.csv", index=False)

    summary = {
        "seed": SEED,
        "images_per_class": SAMPLE_PER_CLASS,
        "total_images": len(df),
        "counts": df["class"].value_counts().to_dict(),
        "source_split": "test",
    }

    with open(OUTPUT / "selection_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    # Contact sheet: 10 columns x 10 rows
    thumb_w, thumb_h = 150, 175
    cols = 10
    rows = 10

    sheet = Image.new(
        "RGB",
        (cols * thumb_w, rows * thumb_h),
        "white"
    )
    draw = ImageDraw.Draw(sheet)

    for i, row in df.iterrows():
        with Image.open(row["image_path"]) as img:
            img = img.convert("RGB")
            img.thumbnail((thumb_w - 8, 135))

        x = (i % cols) * thumb_w
        y = (i // cols) * thumb_h

        sheet.paste(img, (x + 4, y + 4))
        draw.text(
            (x + 4, y + 142),
            f"{i + 1}. {row['class'][:12]}",
            fill="black"
        )

    sheet.save(OUTPUT / "sample_100_contact_sheet.jpg", quality=92)

    print("\n=== SAMPLE SELECTION COMPLETE ===")
    print(df.groupby("class").size().to_string())
    print("\nTotal:", len(df))
    print("Manifest:", OUTPUT / "sample_100_manifest.csv")
    print("Contact sheet:", OUTPUT / "sample_100_contact_sheet.jpg")


if __name__ == "__main__":
    main()
