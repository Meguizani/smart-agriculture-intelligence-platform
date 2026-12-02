from pathlib import Path
import csv
import random
import io

from PIL import Image, ImageDraw
from rembg import remove, new_session

# Configuration
DATASET = Path("data/processed/maize_disease/grouped_v1/test")
OUTPUT = Path("reports/ai_crop_intelligence/background_ablation")

SAMPLE_DIR = OUTPUT / "sample"
MASK_DIR = OUTPUT / "masks"
FOREGROUND_DIR = OUTPUT / "foreground"

CLASSES = [
    "Common_Rust",
    "Gray_Leaf_Spot",
    "Healthy",
    "Northern_Leaf_Blight",
]

SAMPLES_PER_CLASS = 3
SEED = 42
BACKGROUND_COLOR = (128, 128, 128)

for directory in [SAMPLE_DIR, MASK_DIR, FOREGROUND_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# U2-Net avec CPU uniquement
print("Loading U2-Net model...")
session = new_session(
    "u2net",
    providers=["CPUExecutionProvider"]
)

rng = random.Random(SEED)
records = []
comparison_images = []

for class_name in CLASSES:
    class_dir = DATASET / class_name

    images = sorted([
        p for p in class_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])

    if len(images) < SAMPLES_PER_CLASS:
        raise RuntimeError(f"Not enough images in {class_name}")

    selected = sorted(
        rng.sample(images, SAMPLES_PER_CLASS)
    )

    print(f"\nProcessing {class_name}: {len(selected)} images")

    for index, image_path in enumerate(selected, start=1):
        image_id = f"{class_name}_{index:02d}"

        original = Image.open(image_path).convert("RGB")

        # Segmentation
        result = remove(original, session=session)

        if isinstance(result, bytes):
            result = Image.open(io.BytesIO(result))

        result = result.convert("RGBA")

        # Alpha channel = segmentation mask
        alpha = result.getchannel("A")

        # Binary mask for visual inspection
        binary_mask = alpha.point(
            lambda value: 255 if value >= 128 else 0
        )

        # Foreground composited on neutral gray
        background = Image.new(
            "RGBA",
            result.size,
            (*BACKGROUND_COLOR, 255)
        )

        foreground = Image.alpha_composite(
            background, result
        ).convert("RGB")

        # Save outputs
        original_path = SAMPLE_DIR / f"{image_id}_original.jpg"
        mask_path = MASK_DIR / f"{image_id}_mask.png"
        foreground_path = FOREGROUND_DIR / f"{image_id}_foreground.jpg"

        original.save(original_path, quality=95)
        binary_mask.save(mask_path)
        foreground.save(foreground_path, quality=95)

        # Segmentation coverage
        mask_pixels = list(binary_mask.getdata())
        foreground_ratio = (
            sum(1 for p in mask_pixels if p > 0)
            / len(mask_pixels)
        )

        records.append({
            "image_id": image_id,
            "source_image": str(image_path),
            "class": class_name,
            "foreground_ratio": round(foreground_ratio, 4),
            "original": str(original_path),
            "mask": str(mask_path),
            "foreground": str(foreground_path),
        })

        # Contact sheet: original | mask | foreground
        cell_width = 256
        label_height = 28

        panel = Image.new(
            "RGB",
            (cell_width * 3, 256 + label_height),
            "white"
        )

        panel.paste(original.resize((256, 256)), (0, label_height))
        panel.paste(
            binary_mask.convert("RGB").resize((256, 256)),
            (256, label_height)
        )
        panel.paste(
            foreground.resize((256, 256)),
            (512, label_height)
        )

        draw = ImageDraw.Draw(panel)
        draw.text((5, 7), f"{class_name} - Original", fill="black")
        draw.text((261, 7), "Mask", fill="black")
        draw.text((517, 7), "Foreground", fill="black")

        comparison_images.append((class_name, panel))

        print(
            f"  {image_path.name}: "
            f"foreground={foreground_ratio:.1%}"
        )

# Save CSV
csv_path = OUTPUT / "segmentation_sample_report.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

# Save contact sheet
columns = 1
rows = len(comparison_images)
panel_width = 768
panel_height = 284

contact_sheet = Image.new(
    "RGB",
    (panel_width, rows * panel_height),
    "white"
)

for i, (_, panel) in enumerate(comparison_images):
    contact_sheet.paste(panel, (0, i * panel_height))

contact_path = OUTPUT / "segmentation_contact_sheet.jpg"
contact_sheet.save(contact_path, quality=95)

print("\n========== SEGMENTATION SUMMARY ==========")

for class_name in CLASSES:
    ratios = [
        row["foreground_ratio"]
        for row in records
        if row["class"] == class_name
    ]

    print(
        f"{class_name}: "
        f"mean foreground={sum(ratios)/len(ratios):.1%}, "
        f"min={min(ratios):.1%}, "
        f"max={max(ratios):.1%}"
    )

print("\nGenerated files:")
print(f"Contact sheet: {contact_path}")
print(f"CSV report: {csv_path}")
print(f"Originals: {SAMPLE_DIR}")
print(f"Masks: {MASK_DIR}")
print(f"Foreground: {FOREGROUND_DIR}")
