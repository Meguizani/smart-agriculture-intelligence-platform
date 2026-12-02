from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image

manifest = Path(
    "reports/ai_crop_intelligence/background_ablation_100/"
    "sample_100_manifest.csv"
)

output = manifest.parent / "image_audit.csv"
df = pd.read_csv(manifest)

results = []

for _, row in df.iterrows():
    image_path = Path(row["image_path"])

    with Image.open(image_path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)

    brightness = arr.mean(axis=2)

    h, w = brightness.shape
    border = np.zeros((h, w), dtype=bool)
    border[:10, :] = True
    border[-10:, :] = True
    border[:, :10] = True
    border[:, -10:] = True

    results.append({
        "image_id": row["image_id"],
        "class": row["class"],
        "dark_pixel_ratio": float((brightness < 30).mean()),
        "bright_pixel_ratio": float((brightness > 220).mean()),
        "dark_border_ratio": float((brightness[border] < 30).mean()),
        "mean_brightness": float(brightness.mean()),
    })

result = pd.DataFrame(results)
result.to_csv(output, index=False)

print("\n=== IMAGE AUDIT ===")
print(
    result.groupby("class")[
        ["dark_pixel_ratio", "dark_border_ratio", "mean_brightness"]
    ].mean().round(3).to_string()
)

print("\nImages with more than 20% dark pixels:")
print(
    result[result.dark_pixel_ratio > 0.20][
        ["image_id", "class", "dark_pixel_ratio"]
    ].to_string(index=False)
)

print("\nSaved:", output)
