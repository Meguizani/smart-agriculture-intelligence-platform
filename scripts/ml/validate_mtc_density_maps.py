from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path("data/processed/mtc_uav/patches_v2")
MANIFEST = pd.read_csv(
    "data/processed/mtc_uav/patch_manifest.csv"
)

errors = []
checked = 0
max_error = 0.0
preview = None

for row in MANIFEST.itertuples(index=False):
    stem = Path(row.filename).stem
    name = f"{stem}_{row.patch_id}"

    image_path = ROOT / row.split / "images" / f"{name}.png"
    density_path = ROOT / row.split / "density_maps" / f"{name}.npy"

    if not image_path.exists() or not density_path.exists():
        errors.append(f"Missing pair: {name}")
        continue

    with Image.open(image_path) as img:
        if img.size != (512, 512):
            errors.append(f"Wrong image size: {name}")

    density = np.load(density_path)

    if density.shape != (512, 512):
        errors.append(f"Wrong density shape: {name}")
        continue

    if not np.isfinite(density).all():
        errors.append(f"Non-finite values: {name}")
        continue

    actual = float(density.sum())
    expected = int(row.point_count)
    error = abs(actual - expected)

    max_error = max(max_error, error)

    if error > 1e-4:
        errors.append(
            f"Count mismatch: {name}, "
            f"expected={expected}, actual={actual}"
        )

    if preview is None and expected > 0:
        preview = (image_path, density_path, expected)

    checked += 1

print("\n========== DATASET VALIDATION ==========")
print("Pairs checked:", checked)
print("Expected pairs:", len(MANIFEST))
print("Maximum count error:", max_error)
print("Errors:", len(errors))

for error in errors[:20]:
    print(error)

if preview:
    print("\nPreview candidate:")
    print("Image:", preview[0])
    print("Density:", preview[1])
    print("Expected points:", preview[2])

if errors or checked != len(MANIFEST):
    raise SystemExit("Validation failed.")
else:
    print("\nSUCCESS: All patch pairs validated.")
