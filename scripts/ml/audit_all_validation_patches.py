
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path.cwd()

MANIFEST_FILE = ROOT / "data/processed/mtc_uav/patch_manifest.csv"
POINTS_FILE = ROOT / "data/processed/mtc_uav/maize_tassel_points.csv"

OUT = ROOT / "reports/mtc_sampling/full_validation_audit"
OUT.mkdir(parents=True, exist_ok=True)

manifest = pd.read_csv(MANIFEST_FILE)
points = pd.read_csv(POINTS_FILE)

val = manifest[manifest["split"] == "val"].copy()

points["x"] = pd.to_numeric(points["x"], errors="coerce")
points["y"] = pd.to_numeric(points["y"], errors="coerce")
points = points.dropna(subset=["x", "y"])

# Préparer les annotations par image
points_by_image = {
    name: group[["x", "y"]].to_numpy()
    for name, group in points.groupby("filename")
}

results = []

for row in val.itertuples(index=False):
    coords = points_by_image.get(
        row.filename,
        np.empty((0, 2))
    )

    x0, y0 = float(row.x0), float(row.y0)
    x1 = x0 + float(row.width)
    y1 = y0 + float(row.height)

    if len(coords):
        inside = (
            (coords[:, 0] >= x0) &
            (coords[:, 0] < x1) &
            (coords[:, 1] >= y0) &
            (coords[:, 1] < y1)
        )
        actual = int(inside.sum())
    else:
        actual = 0

    expected = int(row.point_count)

    results.append({
        "filename": row.filename,
        "patch_id": row.patch_id,
        "manifest_count": expected,
        "recomputed_count": actual,
        "difference": actual - expected,
        "status": (
            "MATCH" if actual == expected
            else "MISMATCH"
        )
    })

audit = pd.DataFrame(results)

audit.to_csv(
    OUT / "validation_patch_audit.csv",
    index=False
)

empty_count = int((audit.recomputed_count == 0).sum())
nonempty_count = int((audit.recomputed_count > 0).sum())
mismatch_count = int((audit.status == "MISMATCH").sum())

summary = f"""
FULL VALIDATION PATCH AUDIT
===========================

Total patches: {len(audit)}
Empty patches: {empty_count}
Non-empty patches: {nonempty_count}
Mismatches: {mismatch_count}

Consistency rate:
{(audit.status == "MATCH").mean() * 100:.4f}%
"""

(OUT / "summary.txt").write_text(
    summary,
    encoding="utf-8"
)

print(summary)

if mismatch_count:
    print("MISMATCHES:")
    print(
        audit[audit.status == "MISMATCH"].to_string(
            index=False
        )
    )

print("CSV:", OUT / "validation_patch_audit.csv")
print("Summary:", OUT / "summary.txt")
