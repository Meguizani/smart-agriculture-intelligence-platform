from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import math

ROOT = Path(
    "data/external/mtc_uav/"
    "maize_tassels_counting_uav_dataset"
)

OUTPUT = Path("data/processed/mtc_uav/patches_v2")

MANIFEST = Path(
    "data/processed/mtc_uav/patch_manifest.csv"
)

POINTS = Path(
    "data/processed/mtc_uav/maize_tassel_points.csv"
)

PATCH_SIZE = 512
SIGMA = 4.0
RADIUS = math.ceil(3 * SIGMA)

if OUTPUT.exists() and any(OUTPUT.iterdir()):
    raise FileExistsError(
        f"{OUTPUT} n'est pas vide. "
        "Aucun fichier ne sera écrasé."
    )

manifest = pd.read_csv(MANIFEST)
points = pd.read_csv(POINTS)

points_by_image = {
    name: group
    for name, group in points.groupby("filename")
}

# Préparer une petite fenêtre gaussienne normalisée.
axis = np.arange(-RADIUS, RADIUS + 1)
xx, yy = np.meshgrid(axis, axis)

kernel = np.exp(
    -(xx**2 + yy**2) / (2 * SIGMA**2)
).astype(np.float32)

def make_density_map(local_points):
    density = np.zeros(
        (PATCH_SIZE, PATCH_SIZE),
        dtype=np.float32
    )

    for x, y in local_points:
        ix = int(round(x))
        iy = int(round(y))

        x0 = max(0, ix - RADIUS)
        x1 = min(PATCH_SIZE, ix + RADIUS + 1)
        y0 = max(0, iy - RADIUS)
        y1 = min(PATCH_SIZE, iy + RADIUS + 1)

        kx0 = x0 - (ix - RADIUS)
        kx1 = kx0 + (x1 - x0)
        ky0 = y0 - (iy - RADIUS)
        ky1 = ky0 + (y1 - y0)

        local_kernel = kernel[ky0:ky1, kx0:kx1]
        local_kernel = local_kernel / local_kernel.sum()

        density[y0:y1, x0:x1] += local_kernel

    return density

generated = 0
total_points = 0
max_sum_error = 0.0
errors = []

for split in ["train", "val"]:
    subset = manifest[manifest["split"] == split]

    image_dir = OUTPUT / split / "images"
    density_dir = OUTPUT / split / "density_maps"

    image_dir.mkdir(parents=True, exist_ok=True)
    density_dir.mkdir(parents=True, exist_ok=True)

    # Ouvrir chaque image une seule fois.
    for filename, image_patches in subset.groupby("filename"):
        try:
            source = ROOT / "images" / filename
            image_points = points_by_image[filename]

            with Image.open(source) as img:
                original = img.convert("RGB")

                for row in image_patches.itertuples(index=False):
                    x0 = int(row.x0)
                    y0 = int(row.y0)

                    patch = original.crop((
                        x0, y0,
                        x0 + PATCH_SIZE,
                        y0 + PATCH_SIZE
                    ))

                    mask = (
                        (image_points["x"] >= x0) &
                        (image_points["x"] < x0 + PATCH_SIZE) &
                        (image_points["y"] >= y0) &
                        (image_points["y"] < y0 + PATCH_SIZE)
                    )

                    selected = image_points.loc[mask]

                    local_points = [
                        (x - x0, y - y0)
                        for x, y in zip(
                            selected["x"],
                            selected["y"]
                        )
                    ]

                    density = make_density_map(local_points)

                    expected = len(local_points)
                    actual = float(density.sum())
                    sum_error = abs(actual - expected)

                    max_sum_error = max(
                        max_sum_error, sum_error
                    )

                    if sum_error > 1e-4:
                        raise ValueError(
                            f"Density sum incorrect: "
                            f"{filename}, {row.patch_id}, "
                            f"expected={expected}, actual={actual}"
                        )

                    stem = Path(filename).stem
                    output_name = (
                        f"{stem}_{row.patch_id}"
                    )

                    patch.save(
                        image_dir / f"{output_name}.png"
                    )

                    np.save(
                        density_dir / f"{output_name}.npy",
                        density
                    )

                    generated += 1
                    total_points += expected

            if generated % 1400 == 0:
                print(
                    f"Progress: {generated}/"
                    f"{len(manifest)} patches"
                )

        except Exception as exc:
            errors.append((filename, str(exc)))
            print("ERROR:", filename, exc)

print("\n========== GENERATION REPORT ==========")
print("Generated patches:", generated)
print("Expected patches:", len(manifest))
print("Point contributions:", total_points)
print("Maximum density sum error:", max_sum_error)
print("Errors:", len(errors))
print("Output:", OUTPUT)

if generated != len(manifest) or errors:
    raise RuntimeError(
        "Generation incomplete. Inspect errors."
    )
