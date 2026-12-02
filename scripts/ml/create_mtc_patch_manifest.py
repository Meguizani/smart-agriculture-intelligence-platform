from pathlib import Path
import pandas as pd
from PIL import Image
import math

ROOT = Path(
    "data/external/mtc_uav/"
    "maize_tassels_counting_uav_dataset"
)

IMAGE_DIR = ROOT / "images"
POINTS_FILE = Path(
    "data/processed/mtc_uav/maize_tassel_points.csv"
)

OUTPUT_DIR = Path("data/processed/mtc_uav")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PATCH_SIZE = 512
OVERLAP = 128
STRIDE = PATCH_SIZE - OVERLAP

points = pd.read_csv(POINTS_FILE)

def get_positions(length):
    maximum = length - PATCH_SIZE
    positions = list(range(0, maximum + 1, STRIDE))

    if positions[-1] != maximum:
        positions.append(maximum)

    return positions

def read_split(filename):
    result = set()
    with (ROOT / filename).open() as f:
        for line in f:
            if line.strip():
                image_path, _ = line.strip().split("\t")
                result.add(Path(image_path).name)
    return result

train_images = read_split("train.txt")
val_images = read_split("val.txt")

records = []
uncovered_points = 0
total_images = 0

for filename, image_points in points.groupby("filename"):
    if filename in train_images:
        split = "train"
    elif filename in val_images:
        split = "val"
    else:
        raise ValueError(f"Image absent des splits: {filename}")

    image_path = IMAGE_DIR / filename

    with Image.open(image_path) as img:
        width, height = img.size

    xs = get_positions(width)
    ys = get_positions(height)

    covered = set()

    for row_index, point in image_points.iterrows():
        x, y = point["x"], point["y"]

        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(
                f"Point hors image: {filename}, ({x}, {y})"
            )

        covered.add(row_index)

    for y0 in ys:
        for x0 in xs:
            x1 = x0 + PATCH_SIZE
            y1 = y0 + PATCH_SIZE

            mask = (
                (image_points["x"] >= x0) &
                (image_points["x"] < x1) &
                (image_points["y"] >= y0) &
                (image_points["y"] < y1)
            )

            patch_points = int(mask.sum())

            records.append({
                "filename": filename,
                "split": split,
                "patch_id": f"x{x0}_y{y0}",
                "x0": x0,
                "y0": y0,
                "width": PATCH_SIZE,
                "height": PATCH_SIZE,
                "point_count": patch_points
            })

    total_images += 1

manifest = pd.DataFrame(records)

output_file = OUTPUT_DIR / "patch_manifest.csv"
manifest.to_csv(output_file, index=False)

print("\n========== PATCH MANIFEST ==========")
print("Images:", total_images)
print("Patch size:", PATCH_SIZE)
print("Overlap:", OVERLAP)
print("Stride:", STRIDE)
print("Total patches:", len(manifest))
print("Train patches:", (manifest["split"] == "train").sum())
print("Validation patches:", (manifest["split"] == "val").sum())
print("Patches without points:", (manifest["point_count"] == 0).sum())
print("Points in original CSV:", len(points))
print("Points assigned to patches:", manifest["point_count"].sum())
print("Output:", output_file)

print("\n========== PATCH POINT DISTRIBUTION ==========")
print(manifest["point_count"].describe())

print("\n========== PATCHES PER IMAGE ==========")
print(manifest.groupby("filename").size().describe())
