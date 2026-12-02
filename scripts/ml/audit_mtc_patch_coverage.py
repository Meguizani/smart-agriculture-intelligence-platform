from pathlib import Path
from collections import Counter
import pandas as pd

ROOT = Path(
    "data/external/mtc_uav/"
    "maize_tassels_counting_uav_dataset"
)

points = pd.read_csv(
    "data/processed/mtc_uav/maize_tassel_points.csv"
)

manifest = pd.read_csv(
    "data/processed/mtc_uav/patch_manifest.csv"
)

PATCH_SIZE = 512

multiplicity = Counter()
uncovered = []

for filename, group in points.groupby("filename"):
    patches = manifest[manifest["filename"] == filename]

    for point_id, point in group.iterrows():
        x, y = point["x"], point["y"]

        occurrences = (
            (x >= patches["x0"]) &
            (x < patches["x0"] + PATCH_SIZE) &
            (y >= patches["y0"]) &
            (y < patches["y0"] + PATCH_SIZE)
        ).sum()

        multiplicity[occurrences] += 1

        if occurrences == 0:
            uncovered.append((filename, x, y))

print("\n========== POINT COVERAGE AUDIT ==========")
print("Original points:", len(points))
print("Points uncovered:", len(uncovered))
print("Points covered once:", multiplicity[1])
print("Points covered multiple times:",
      sum(v for k, v in multiplicity.items() if k > 1))
print("Maximum multiplicity:", max(multiplicity))
print("Mean multiplicity:",
      sum(k * v for k, v in multiplicity.items()) / len(points))

print("\n========== MULTIPLICITY DISTRIBUTION ==========")
for number, quantity in sorted(multiplicity.items()):
    print(f"{number} patch(es): {quantity} points")

print("\n========== PATCH DISTRIBUTION ==========")
for split in ["train", "val"]:
    subset = manifest[manifest["split"] == split]
    print(f"\n{split.upper()}")
    print("Patches:", len(subset))
    print("Empty patches:", (subset["point_count"] == 0).sum())
    print("Points assigned:", subset["point_count"].sum())

if uncovered:
    print("\nUncovered examples:", uncovered[:10])
