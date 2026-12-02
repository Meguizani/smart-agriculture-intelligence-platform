from pathlib import Path
from PIL import Image, ImageDraw
from rembg import remove, new_session
import csv
import io

ROOT = Path("data/processed/maize_disease/grouped_v1/test")
OUT = Path("reports/ai_crop_intelligence/background_ablation/isnet")

MASK_DIR = OUT / "masks"
FG_DIR = OUT / "foreground"

MASK_DIR.mkdir(parents=True, exist_ok=True)
FG_DIR.mkdir(parents=True, exist_ok=True)

classes = [
    "Common_Rust",
    "Gray_Leaf_Spot",
    "Healthy",
    "Northern_Leaf_Blight",
]

# Use exactly the same 12 images as the U2-Net experiment.
u2net_csv = Path(
    "reports/ai_crop_intelligence/background_ablation/"
    "segmentation_sample_report.csv"
)

with open(u2net_csv, newline="", encoding="utf-8") as f:
    samples = list(csv.DictReader(f))

print("Loading IS-Net model...")
session = new_session(
    "isnet-general-use",
    providers=["CPUExecutionProvider"]
)

records = []
panels = []

for sample in samples:
    image_id = sample["image_id"]
    image_path = Path(sample["source_image"])

    original = Image.open(image_path).convert("RGB")

    result = remove(original, session=session)

    if isinstance(result, bytes):
        result = Image.open(io.BytesIO(result))

    result = result.convert("RGBA")

    alpha = result.getchannel("A")
    mask = alpha.point(
        lambda value: 255 if value >= 128 else 0
    )

    gray = Image.new(
        "RGBA",
        result.size,
        (128, 128, 128, 255)
    )

    foreground = Image.alpha_composite(
        gray, result
    ).convert("RGB")

    mask_path = MASK_DIR / f"{image_id}_mask.png"
    foreground_path = FG_DIR / f"{image_id}_foreground.jpg"

    mask.save(mask_path)
    foreground.save(foreground_path, quality=95)

    ratio = sum(mask.getdata()) / (255 * mask.width * mask.height)

    records.append({
        "image_id": image_id,
        "class": sample["class"],
        "foreground_ratio": round(ratio, 4),
        "mask": str(mask_path),
        "foreground": str(foreground_path),
    })

    w, h = 256, 256
    panel = Image.new("RGB", (w * 3, h + 28), "white")

    panel.paste(original.resize((w, h)), (0, 28))
    panel.paste(mask.convert("RGB").resize((w, h)), (w, 28))
    panel.paste(foreground.resize((w, h)), (w * 2, 28))

    draw = ImageDraw.Draw(panel)
    draw.text((5, 7), f"{image_id} Original", fill="black")
    draw.text((w + 5, 7), "IS-Net Mask", fill="black")
    draw.text((2 * w + 5, 7), "Foreground", fill="black")

    panels.append(panel)

csv_path = OUT / "isnet_segmentation_report.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

contact = Image.new(
    "RGB",
    (768, len(panels) * 284),
    "white"
)

for i, panel in enumerate(panels):
    contact.paste(panel, (0, i * 284))

contact_path = OUT / "isnet_contact_sheet.jpg"
contact.save(contact_path, quality=95)

print("\n========== IS-NET RESULTS ==========")

for class_name in classes:
    values = [
        r["foreground_ratio"]
        for r in records
        if r["class"] == class_name
    ]

    print(
        f"{class_name}: mean={sum(values)/len(values):.1%}, "
        f"min={min(values):.1%}, max={max(values):.1%}"
    )

print("\nContact sheet:", contact_path)
print("CSV report:", csv_path)
