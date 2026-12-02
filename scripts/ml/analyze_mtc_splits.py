from pathlib import Path
from collections import Counter
import pandas as pd

ROOT = Path(
    "data/external/mtc_uav/"
    "maize_tassels_counting_uav_dataset"
)

POINTS_FILE = Path(
    "data/processed/mtc_uav/maize_tassel_points.csv"
)

points = pd.read_csv(POINTS_FILE)

def read_split(filename):
    result = []

    with (ROOT / filename).open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            image_path, label_path = line.split("\t")
            image_name = Path(image_path).name
            result.append(image_name)

    return result

train_images = read_split("train.txt")
val_images = read_split("val.txt")

for split_name, filenames in [
    ("TRAIN", train_images),
    ("VALIDATION", val_images)
]:
    counts = (
        points[points["filename"].isin(filenames)]
        .groupby("filename")
        .size()
    )

    print(f"\n========== {split_name} ==========")
    print("Images:", len(filenames))
    print("Images with points:", len(counts))
    print("Total points:", counts.sum())
    print(counts.describe())

    print("\nQuantiles:")
    print(counts.quantile([0, .25, .50, .75, 1]))

print("\n========== SPLIT CHECK ==========")
print("Train/Val overlap:",
      len(set(train_images) & set(val_images)))
print("Total unique images:",
      len(set(train_images) | set(val_images)))
