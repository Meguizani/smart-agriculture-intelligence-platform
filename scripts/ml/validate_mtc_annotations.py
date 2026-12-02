from pathlib import Path
from collections import Counter
import pandas as pd
import json
from PIL import Image

ROOT = Path(
    "data/external/mtc_uav/"
    "maize_tassels_counting_uav_dataset"
)

LABEL_DIR = ROOT / "labels"
IMAGE_DIR = ROOT / "images"

invalid_reasons = Counter()
out_of_bounds = []
count_mismatches = []
checked_images = 0
valid_points = 0

for csv_file in sorted(LABEL_DIR.glob("*.csv")):
    df = pd.read_csv(csv_file)

    if df.empty:
        continue

    filename = str(df.iloc[0]["filename"])
    image_path = IMAGE_DIR / filename

    if not image_path.exists():
        invalid_reasons["missing_image"] += 1
        continue

    try:
        with Image.open(image_path) as img:
            width, height = img.size
    except Exception:
        invalid_reasons["unreadable_image"] += 1
        continue

    checked_images += 1
    image_points = 0

    for _, row in df.iterrows():
        try:
            shape = json.loads(row["region_shape_attributes"])

            if shape.get("name") != "point":
                invalid_reasons["not_a_point"] += 1
                continue

            x = float(shape["cx"])
            y = float(shape["cy"])

            if not (0 <= x < width and 0 <= y < height):
                invalid_reasons["out_of_bounds"] += 1
                out_of_bounds.append(
                    (filename, x, y, width, height)
                )
                continue

            image_points += 1
            valid_points += 1

        except Exception:
            invalid_reasons["malformed_annotation"] += 1

    try:
        expected = int(df["region_count"].iloc[0])
        if expected != len(df):
            count_mismatches.append(
                (filename, expected, len(df))
            )
    except Exception:
        invalid_reasons["invalid_region_count"] += 1

print("\n========== VALIDATION REPORT ==========")
print("Images checked:", checked_images)
print("Valid points:", valid_points)
print("Invalid reasons:", dict(invalid_reasons))
print("Images with region_count mismatch:", len(count_mismatches))
print("Out-of-bounds examples:", out_of_bounds[:10])
print("Count mismatch examples:", count_mismatches[:10])
