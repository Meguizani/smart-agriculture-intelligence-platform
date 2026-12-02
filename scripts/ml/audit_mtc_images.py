from pathlib import Path
from collections import Counter, defaultdict
import pandas as pd
import hashlib
from PIL import Image

ROOT = Path(
    "data/external/mtc_uav/"
    "maize_tassels_counting_uav_dataset"
)
IMAGE_DIR = ROOT / "images"
POINTS_FILE = Path(
    "data/processed/mtc_uav/maize_tassel_points.csv"
)

points = pd.read_csv(POINTS_FILE)
counts = points.groupby("filename").size()

dimensions = Counter()
hash_groups = defaultdict(list)
errors = []

for filename in sorted(counts.index):
    path = IMAGE_DIR / filename

    try:
        with Image.open(path) as img:
            dimensions[img.size] += 1

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hash_groups[digest].append(filename)

    except Exception as exc:
        errors.append((filename, str(exc)))

duplicates = {
    digest: files
    for digest, files in hash_groups.items()
    if len(files) > 1
}

print("\n========== IMAGE AUDIT ==========")
print("Images analyzed:", len(counts))
print("\nImage dimensions:")
for size, number in dimensions.most_common():
    print(f"{size}: {number} images")

print("\nExact duplicate groups:", len(duplicates))
for files in list(duplicates.values())[:20]:
    print(files)

print("\nUnreadable images:", len(errors))
for error in errors[:10]:
    print(error)

print("\n========== POINT COUNT DISTRIBUTION ==========")
print(counts.describe())

print("\n========== COUNT QUANTILES ==========")
print(counts.quantile([0, .25, .50, .75, 1]))
