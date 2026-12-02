from pathlib import Path
import pandas as pd
import json

ROOT = Path(
    "data/external/mtc_uav/"
    "maize_tassels_counting_uav_dataset"
)

LABEL_DIR = ROOT / "labels"
IMAGE_DIR = ROOT / "images"
OUTPUT_DIR = Path("data/processed/mtc_uav")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

records = []
empty_annotations = 0
invalid_annotations = 0
images_seen = set()

for csv_file in sorted(LABEL_DIR.glob("*.csv")):
    df = pd.read_csv(csv_file)

    if df.empty:
        continue

    filename = str(df.iloc[0]["filename"])
    images_seen.add(filename)

    for _, row in df.iterrows():
        try:
            shape = json.loads(row["region_shape_attributes"])

            if shape == {}:
                empty_annotations += 1
                continue

            if shape.get("name") != "point":
                invalid_annotations += 1
                continue

            x = float(shape["cx"])
            y = float(shape["cy"])

            records.append({
                "filename": filename,
                "x": x,
                "y": y,
                "class": "maize_tassel"
            })

        except (ValueError, TypeError, KeyError):
            invalid_annotations += 1

result = pd.DataFrame(
    records,
    columns=["filename", "x", "y", "class"]
)

output_file = OUTPUT_DIR / "maize_tassel_points.csv"
result.to_csv(output_file, index=False)

print("\n========== MTC UAV PREPARATION ==========")
print("Images found:", len(images_seen))
print("Images with annotations:", result["filename"].nunique())
print("Valid points:", len(result))
print("Empty annotations ignored:", empty_annotations)
print("Other invalid annotations:", invalid_annotations)
print("Missing images:", sum(
    not (IMAGE_DIR / name).exists()
    for name in images_seen
))
print("Output:", output_file)

print("\n========== PREVIEW ==========")
print(result.head(10))

print("\n========== POINTS PER IMAGE ==========")
counts = result.groupby("filename").size()
print(counts.describe())
