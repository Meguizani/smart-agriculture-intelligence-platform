import csv
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path.cwd()

CSV_PATH = ROOT / (
    "reports/ai_crop_intelligence/background_ablation/"
    "segmentation_sample_report.csv"
)

OUT = ROOT / (
    "reports/ai_crop_intelligence/background_ablation/"
    "sam2_pilot/prompt_preview_12_images.jpg"
)

# Same prompts as the successful first image.
points = [
    (128, 128, 1),
    (145, 65, 1),
    (155, 190, 1),
    (5, 5, 0),
    (250, 5, 0),
    (5, 250, 0),
]

with open(CSV_PATH, newline="", encoding="utf-8") as f:
    samples = list(csv.DictReader(f))

thumb_size = (256, 256)
cell_width = 300
cell_height = 300
columns = 3
rows = (len(samples) + columns - 1) // columns

sheet = Image.new(
    "RGB",
    (columns * cell_width, rows * cell_height),
    "white"
)

for i, sample in enumerate(samples):
    image_path = ROOT / sample["source_image"]
    image = Image.open(image_path).convert("RGB")
    image = image.resize(thumb_size)

    draw = ImageDraw.Draw(image)

    for x, y, label in points:
        color = "lime" if label == 1 else "red"
        r = 5

        draw.ellipse(
            (x-r, y-r, x+r, y+r),
            fill=color,
            outline="white",
            width=2
        )

    cell = Image.new("RGB", (cell_width, cell_height), "white")
    cell.paste(image, (0, 30))

    d = ImageDraw.Draw(cell)
    d.text(
        (5, 8),
        f'{sample["image_id"]} | {sample["class"]}',
        fill="black"
    )

    col = i % columns
    row = i // columns

    sheet.paste(
        cell,
        (col * cell_width, row * cell_height)
    )

sheet.save(OUT, quality=95)
print("Generated:", OUT)
