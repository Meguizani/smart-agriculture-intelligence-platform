
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
import cv2

ROOT = Path("data/processed/maize_disease/raw")
OUTPUT = Path("reports/data_analysis")
OUTPUT.mkdir(parents=True, exist_ok=True)

records = []

for path in ROOT.rglob("*"):
    if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue

    with Image.open(path) as img:
        rgb = np.array(img.convert("RGB"))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    records.append({
        "image": str(path),
        "class": path.parent.name,
        "width": rgb.shape[1],
        "height": rgb.shape[0],
        "brightness": brightness,
        "contrast": contrast,
        "blur_score": blur_score,
        "red_mean": float(rgb[:, :, 0].mean()),
        "green_mean": float(rgb[:, :, 1].mean()),
        "blue_mean": float(rgb[:, :, 2].mean()),
    })

df = pd.DataFrame(records)

print("DATA QUALITY REPORT")
print("=" * 60)
print("Total images:", len(df))

print("\nGLOBAL STATISTICS")
print(df[["brightness", "contrast", "blur_score"]].describe())

print("\nSTATISTICS BY CLASS")
print(
    df.groupby("class")[["brightness", "contrast", "blur_score"]]
    .mean()
    .round(2)
)

print("\nLOW SHARPNESS CANDIDATES (lowest 20)")
print(
    df.nsmallest(20, "blur_score")[
        ["image", "class", "blur_score", "brightness"]
    ].to_string(index=False)
)

output_file = OUTPUT / "image_quality_report.csv"
df.to_csv(output_file, index=False)

print("\nReport saved:", output_file)

