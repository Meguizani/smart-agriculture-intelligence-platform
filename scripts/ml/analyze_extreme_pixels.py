from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd

ROOT = Path("data/processed/maize_disease/raw")
OUTPUT = Path("reports/data_analysis")
OUTPUT.mkdir(parents=True, exist_ok=True)

records = []

for path in ROOT.rglob("*"):
    if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue

    with Image.open(path) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)

    pixels = rgb.reshape(-1, 3)

    brightness = pixels.mean(axis=1)

    dark_pixels = np.all(pixels <= 5, axis=1)
    bright_pixels = np.all(pixels >= 250, axis=1)

    records.append({
        "image": str(path),
        "class": path.parent.name,
        "brightness_mean": brightness.mean(),
        "dark_pixel_pct": dark_pixels.mean() * 100,
        "bright_pixel_pct": bright_pixels.mean() * 100,
        "red_mean": pixels[:, 0].mean(),
        "green_mean": pixels[:, 1].mean(),
        "blue_mean": pixels[:, 2].mean(),
    })

df = pd.DataFrame(records)

print("\nEXTREME PIXEL ANALYSIS")
print("=" * 75)

stats = df.groupby("class").agg(
    images=("image", "count"),
    brightness=("brightness_mean", "mean"),
    dark_pixels_pct=("dark_pixel_pct", "mean"),
    bright_pixels_pct=("bright_pixel_pct", "mean"),
    red=("red_mean", "mean"),
    green=("green_mean", "mean"),
    blue=("blue_mean", "mean"),
)

print(stats.round(3).to_string())

print("\nIMAGES WITH THE HIGHEST DARK PIXEL PERCENTAGE")
print(
    df.nlargest(10, "dark_pixel_pct")[
        ["image", "class", "dark_pixel_pct"]
    ].to_string(index=False)
)

df.to_csv(OUTPUT / "extreme_pixel_analysis.csv", index=False)

print("\nReport saved:", OUTPUT / "extreme_pixel_analysis.csv")
