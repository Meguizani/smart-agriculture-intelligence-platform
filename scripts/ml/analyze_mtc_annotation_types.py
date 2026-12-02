from pathlib import Path
from collections import Counter, defaultdict
import pandas as pd
import json

ROOT = Path(
    "data/external/mtc_uav/"
    "maize_tassels_counting_uav_dataset"
)
LABEL_DIR = ROOT / "labels"

shape_types = Counter()
examples = defaultdict(list)
mismatch_details = []

for csv_file in sorted(LABEL_DIR.glob("*.csv")):
    df = pd.read_csv(csv_file)

    if df.empty:
        continue

    filename = str(df.iloc[0]["filename"])
    image_types = Counter()

    for _, row in df.iterrows():
        try:
            shape = json.loads(row["region_shape_attributes"])
            shape_name = shape.get("name", "unknown")
        except Exception:
            shape_name = "malformed_json"

        shape_types[shape_name] += 1
        image_types[shape_name] += 1

        if len(examples[shape_name]) < 5:
            examples[shape_name].append({
                "image": filename,
                "annotation": row["region_shape_attributes"]
            })

    expected = int(df["region_count"].iloc[0])
    actual_points = image_types.get("point", 0)

    if expected != actual_points:
        mismatch_details.append({
            "image": filename,
            "region_count": expected,
            "total_rows": len(df),
            "point_annotations": actual_points,
            "other_annotations": len(df) - actual_points
        })

print("\n========== ANNOTATION TYPE DISTRIBUTION ==========")
for name, count in shape_types.items():
    print(f"{name}: {count}")

print("\n========== EXAMPLES ==========")
for name, items in examples.items():
    print(f"\nType: {name}")
    for item in items:
        print(item)

print("\n========== COUNT MISMATCH ANALYSIS ==========")
print("Number of mismatched images:", len(mismatch_details))

for item in mismatch_details[:15]:
    print(item)

if mismatch_details:
    pd.DataFrame(mismatch_details).to_csv(
        "reports/mtc_count_mismatches.csv",
        index=False
    )
    print("\nReport saved: reports/mtc_count_mismatches.csv")
