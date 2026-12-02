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

    r, g, b = [rgb[:, :, i].astype(float) for i in range(3)]

    # Pixel categories: exploratory color proxies, not semantic segmentation
    black = (r <= 5) & (g <= 5) & (b <= 5)

    gray = (
        (np.abs(r - g) <= 12) &
        (np.abs(g - b) <= 12) &
        (r > 20) & (r < 220)
    )

    green = (
        (g > r * 1.10) &
        (g > b * 1.05) &
        (g > 35)
    )

    records.append({
        "image": str(path),
        "class": path.parent.name,
        "black_pct": black.mean() * 100,
        "gray_pct": gray.mean() * 100,
        "green_pct": green.mean() * 100,
    })

df = pd.DataFrame(records)

summary = df.groupby("class").agg(
    images=("image", "count"),
    black_mean=("black_pct", "mean"),
    gray_mean=("gray_pct", "mean"),
    green_mean=("green_pct", "mean"),
    black_median=("black_pct", "median"),
    green_median=("green_pct", "median"),
)

print("\nBACKGROUND / COLOR PROXY ANALYSIS")
print("=" * 75)
print(summary.round(2).to_string())

df.to_csv(OUTPUT / "background_analysis.csv", index=False)

print("\nReport saved:", OUTPUT / "background_analysis.csv")
