
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw

CSV = Path(
    "results/maize_disease/resnet18_finetune/"
    "error_analysis/misclassified_images.csv"
)

OUTPUT = Path(
    "results/maize_disease/resnet18_finetune/"
    "error_analysis/misclassified_gallery.jpg"
)

df = pd.read_csv(CSV)

if df.empty:
    raise ValueError("No misclassified images found.")

thumb_w = 280
thumb_h = 230
header_h = 85
columns = 3
rows = (len(df) + columns - 1) // columns

canvas = Image.new(
    "RGB",
    (columns * thumb_w, rows * (thumb_h + header_h)),
    "white"
)

draw = ImageDraw.Draw(canvas)

for index, row in df.iterrows():
    x = (index % columns) * thumb_w
    y = (index // columns) * (thumb_h + header_h)

    path = Path(row["image_path"])

    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((thumb_w - 10, thumb_h - 10))

    canvas.paste(img, (x + 5, y + header_h))

    confidence = float(row["confidence"]) * 100

    draw.text(
        (x + 5, y + 5),
        f"Error {index + 1}",
        fill="black"
    )
    draw.text(
        (x + 5, y + 25),
        f"True: {row['true_label']}",
        fill="black"
    )
    draw.text(
        (x + 5, y + 45),
        f"Predicted: {row['predicted_label']}",
        fill="red"
    )
    draw.text(
        (x + 5, y + 65),
        f"Confidence: {confidence:.2f}%",
        fill="black"
    )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
canvas.save(OUTPUT, quality=95)

print("Gallery saved:", OUTPUT)
print("\nError distribution:")
print(
    df.groupby(
        ["true_label", "predicted_label"]
    ).size()
)
