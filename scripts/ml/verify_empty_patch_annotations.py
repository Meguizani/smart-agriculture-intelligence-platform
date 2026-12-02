
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path.cwd()

SAMPLE_FILE = ROOT / "reports/mtc_sampling/audit_50/sampled_patches.csv"
POINTS_FILE = ROOT / "data/processed/mtc_uav/maize_tassel_points.csv"

OUTPUT_DIR = ROOT / "reports/mtc_sampling/audit_50/quantitative"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Charger les données
patches = pd.read_csv(SAMPLE_FILE)
points = pd.read_csv(POINTS_FILE)

required_patch_cols = {
    "filename", "patch_id", "x0", "y0",
    "width", "height", "point_count"
}
required_point_cols = {"filename", "x", "y"}

assert required_patch_cols.issubset(patches.columns)
assert required_point_cols.issubset(points.columns)

# Normaliser les coordonnées
points["x"] = pd.to_numeric(points["x"], errors="coerce")
points["y"] = pd.to_numeric(points["y"], errors="coerce")

points = points.dropna(subset=["x", "y"])

results = []
point_details = []

for _, patch in patches.iterrows():

    filename = patch["filename"]
    x0 = float(patch["x0"])
    y0 = float(patch["y0"])
    width = float(patch["width"])
    height = float(patch["height"])

    x1 = x0 + width
    y1 = y0 + height

    image_points = points[
        points["filename"] == filename
    ].copy()

    # Convention : rectangle semi-ouvert
    # x0 <= x < x1 et y0 <= y < y1
    inside = image_points[
        (image_points["x"] >= x0) &
        (image_points["x"] < x1) &
        (image_points["y"] >= y0) &
        (image_points["y"] < y1)
    ]

    outside = image_points.drop(index=inside.index)

    expected = int(patch["point_count"])
    actual = len(inside)

    status = (
        "CONFIRMED_EMPTY" if actual == 0
        else "ANNOTATION_FOUND"
    )

    results.append({
        "filename": filename,
        "patch_id": patch["patch_id"],
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "manifest_count": expected,
        "recomputed_count": actual,
        "count_difference": actual - expected,
        "image_total_points": len(image_points),
        "points_outside_patch": len(outside),
        "status": status
    })

    # Enregistrer les coordonnées des points
    # réellement présents dans le patch
    for _, point in inside.iterrows():
        point_details.append({
            "filename": filename,
            "patch_id": patch["patch_id"],
            "x": point["x"],
            "y": point["y"],
            "local_x": point["x"] - x0,
            "local_y": point["y"] - y0
        })

# Construire les rapports
audit = pd.DataFrame(results)
details = pd.DataFrame(point_details)

audit_path = OUTPUT_DIR / "empty_patch_audit.csv"
details_path = OUTPUT_DIR / "points_found_inside_patches.csv"
summary_path = OUTPUT_DIR / "empty_patch_audit_summary.txt"

audit.to_csv(audit_path, index=False)
details.to_csv(details_path, index=False)

# Résumé
confirmed = (audit["recomputed_count"] == 0).sum()
suspects = (audit["recomputed_count"] > 0).sum()
mismatches = (
    audit["count_difference"] != 0
).sum()

with open(summary_path, "w", encoding="utf-8") as f:
    f.write("QUANTITATIVE AUDIT OF 50 EMPTY VALIDATION PATCHES\n")
    f.write("=" * 55 + "\n\n")
    f.write(f"Patches examined: {len(audit)}\n")
    f.write(f"Confirmed empty: {confirmed}\n")
    f.write(f"Annotations found inside: {suspects}\n")
    f.write(f"Manifest/count mismatches: {mismatches}\n")
    f.write(
        f"Confirmed empty rate: "
        f"{confirmed / len(audit) * 100:.2f}%\n"
    )

print("\n========== AUDIT RESULTS ==========")
print("Patches examined:", len(audit))
print("Confirmed empty:", confirmed)
print("Annotations found inside:", suspects)
print("Manifest/count mismatches:", mismatches)

print("\nDetailed results:")
print(
    audit[
        ["patch_id", "manifest_count",
         "recomputed_count", "status"]
    ].to_string(index=False)
)

print("\nFiles generated:")
print(audit_path)
print(details_path)
print(summary_path)
