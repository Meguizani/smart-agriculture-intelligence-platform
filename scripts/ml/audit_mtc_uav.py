from pathlib import Path
import pandas as pd
import json

ROOT = Path(
    "data/external/mtc_uav/"
    "maize_tassels_counting_uav_dataset"
)

LABEL_DIR = ROOT / "labels"
IMAGE_DIR = ROOT / "images"

csv_files = sorted(LABEL_DIR.glob("*.csv"))

total_rows = 0
total_points = 0
missing_images = []
invalid_annotations = 0
unique_images = set()
counts = []

for csv_file in csv_files:
    try:
        df = pd.read_csv(csv_file)
        total_rows += len(df)

        if "filename" not in df.columns:
            continue

        for _, row in df.iterrows():
            filename = str(row["filename"])
            unique_images.add(filename)

            image_path = IMAGE_DIR / filename

            if not image_path.exists():
                missing_images.append(filename)

            try:
                shape = json.loads(
                    row["region_shape_attributes"]
                )

                if shape.get("name") == "point":
                    x = float(shape["cx"])
                    y = float(shape["cy"])
                    total_points += 1
                else:
                    invalid_annotations += 1

            except Exception:
                invalid_annotations += 1

        if "region_count" in df.columns and not df.empty:
            counts.append(int(df["region_count"].iloc[0]))

    except Exception as exc:
        print("ERROR:", csv_file.name, exc)

print("\n========== MTC UAV AUDIT ==========")
print("CSV annotation files:", len(csv_files))
print("Annotation rows:", total_rows)
print("Unique image filenames:", len(unique_images))
print("Valid point annotations:", total_points)
print("Invalid annotations:", invalid_annotations)
print("Missing image references:", len(set(missing_images)))

if counts:
    print("Mean points per image:", round(sum(counts) / len(counts), 2))
    print("Minimum points:", min(counts))
    print("Maximum points:", max(counts))
