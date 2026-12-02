
from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

MANIFEST_PATH = (
    ROOT / "data/processed/mtc_uav/patch_manifest.csv"
)

PREDICTIONS_PATH = (
    ROOT / "reports/mtc_normalization/"
    "full_validation_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "reports/mtc_normalization/error_analysis"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load validation manifest in exactly the same order
# as MTCDensityDataset(split="val").
manifest = pd.read_csv(MANIFEST_PATH)
manifest = (
    manifest[manifest["split"] == "val"]
    .reset_index(drop=True)
)

predictions = pd.read_csv(PREDICTIONS_PATH)

# Keep only the two CNN models.
predictions = predictions[
    predictions["model"].isin(["CNN-BN", "CNN-GN"])
].copy()

# Merge predictions with original patch information.
predictions["validation_index"] = (
    predictions["validation_index"].astype(int)
)

manifest["validation_index"] = manifest.index

merged = predictions.merge(
    manifest,
    on="validation_index",
    how="left",
    validate="many_to_one"
)

if merged["filename"].isna().any():
    raise RuntimeError("Some predictions could not be mapped.")

if not (
    merged["target_count"] == merged["point_count"]
).all():
    raise RuntimeError(
        "Mismatch between prediction targets and manifest counts."
    )

# Export complete mapped predictions.
merged.to_csv(
    OUTPUT_DIR / "all_predictions_with_image_info.csv",
    index=False
)

# Extract top 30 errors separately for each CNN.
for model_name in ["CNN-BN", "CNN-GN"]:

    subset = merged[merged["model"] == model_name]

    worst = subset.nlargest(30, "absolute_error")

    columns = [
        "validation_index",
        "filename",
        "patch_id",
        "x0",
        "y0",
        "width",
        "height",
        "target_count",
        "predicted_count",
        "absolute_error",
        "error",
    ]

    print(f"\n========== {model_name}: TOP 30 ==========")

    print(
        worst[columns]
        .round(4)
        .to_string(index=False)
    )

    filename = (
        f"top30_errors_{model_name.lower().replace('-', '_')}.csv"
    )

    worst[columns].to_csv(
        OUTPUT_DIR / filename,
        index=False
    )

# Analyze the concentration of errors by original image.
print("\n========== ERROR CONCENTRATION BY IMAGE ==========")

for model_name in ["CNN-BN", "CNN-GN"]:

    subset = merged[merged["model"] == model_name]

    image_summary = (
        subset.groupby("filename")
        .agg(
            patches=("absolute_error", "size"),
            mean_mae=("absolute_error", "mean"),
            max_error=("absolute_error", "max"),
            total_points=("target_count", "sum"),
        )
        .reset_index()
        .sort_values("mean_mae", ascending=False)
    )

    print(f"\n--- {model_name}: TOP 15 IMAGES ---")

    print(
        image_summary.head(15)
        .round(4)
        .to_string(index=False)
    )

    image_summary.to_csv(
        OUTPUT_DIR /
        f"image_error_summary_{model_name.lower().replace('-', '_')}.csv",
        index=False
    )

print("\nSaved files in:")
print(OUTPUT_DIR)

print("\nIMAGE MAPPING COMPLETED.")
