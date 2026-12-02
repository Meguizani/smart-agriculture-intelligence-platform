from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2

ROOT = Path("data/processed/maize_disease/raw")
OUTPUT = Path("reports/data_analysis")
OUTPUT.mkdir(parents=True, exist_ok=True)

records = []
histograms = {}

for path in ROOT.rglob("*"):
    if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue

    with Image.open(path) as img:
        rgb = np.array(img.convert("RGB"))

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    records.append({
        "image": str(path),
        "class": path.parent.name,
        "red_mean": rgb[:, :, 0].mean(),
        "green_mean": rgb[:, :, 1].mean(),
        "blue_mean": rgb[:, :, 2].mean(),
        "hue_mean": hsv[:, :, 0].mean(),
        "saturation_mean": hsv[:, :, 1].mean(),
        "value_mean": hsv[:, :, 2].mean(),
    })

    class_name = path.parent.name

    if class_name not in histograms:
        histograms[class_name] = {
            "R": np.zeros(256),
            "G": np.zeros(256),
            "B": np.zeros(256),
            "count": 0
        }

    for channel, index in zip(("R", "G", "B"), range(3)):
        histograms[class_name][channel] += np.bincount(
            rgb[:, :, index].ravel(), minlength=256
        )

    histograms[class_name]["count"] += rgb.shape[0] * rgb.shape[1]

df = pd.DataFrame(records)

print("\nCOLOR STATISTICS BY CLASS")
print("=" * 70)

columns = [
    "red_mean", "green_mean", "blue_mean",
    "saturation_mean", "value_mean"
]

print(df.groupby("class")[columns].mean().round(2))

df.to_csv(OUTPUT / "color_statistics.csv", index=False)

# RGB histogram visualization
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
axes = axes.flatten()

for ax, (class_name, values) in zip(axes, sorted(histograms.items())):
    for channel in ("R", "G", "B"):
        normalized = values[channel] / values["count"]
        ax.plot(normalized, label=channel)

    ax.set_title(class_name)
    ax.set_xlabel("Pixel intensity")
    ax.set_ylabel("Normalized frequency")
    ax.legend()
    ax.grid(alpha=0.2)

plt.suptitle("SAIP - RGB Color Distribution by Class")
plt.tight_layout()

plt.savefig(
    OUTPUT / "rgb_distribution_by_class.png",
    dpi=150,
    bbox_inches="tight"
)
plt.close()

print("\nImages analyzed:", len(df))
print("CSV:", OUTPUT / "color_statistics.csv")
print("Chart:", OUTPUT / "rgb_distribution_by_class.png")
