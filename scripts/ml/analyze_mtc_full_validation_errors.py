
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path.cwd()

INPUT = (
    ROOT / "reports" / "mtc_normalization"
    / "full_validation_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "reports" / "mtc_normalization"
    / "error_analysis"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

print("\n========== DATASET ==========")
print("Total prediction rows:", len(df))
print("Models:", df["model"].unique())

# ------------------------------------------------------------
# 1. Prediction distribution by model
# ------------------------------------------------------------

print("\n========== PREDICTION DISTRIBUTION ==========")

distribution = (
    df.groupby("model")
    .agg(
        samples=("target_count", "count"),
        target_mean=("target_count", "mean"),
        prediction_mean=("predicted_count", "mean"),
        prediction_std=("predicted_count", "std"),
        prediction_min=("predicted_count", "min"),
        prediction_max=("predicted_count", "max"),
        mae=("absolute_error", "mean"),
    )
    .reset_index()
)

print(distribution.round(4).to_string(index=False))

distribution.to_csv(
    OUTPUT_DIR / "prediction_distribution.csv",
    index=False
)

# ------------------------------------------------------------
# 2. Error distribution by exact target count
# ------------------------------------------------------------

print("\n========== ERROR BY EXACT COUNT ==========")

for model_name in df["model"].unique():

    subset = df[df["model"] == model_name].copy()

    grouped = (
        subset.groupby("target_count")
        .agg(
            samples=("absolute_error", "count"),
            MAE=("absolute_error", "mean"),
            RMSE=(
                "error",
                lambda x: np.sqrt(np.mean(x ** 2))
            ),
            mean_prediction=("predicted_count", "mean"),
        )
        .reset_index()
    )

    grouped.insert(0, "model", model_name)

    print(f"\n--- {model_name} ---")
    print(grouped.round(4).to_string(index=False))

    grouped.to_csv(
        OUTPUT_DIR /
        f"exact_count_errors_{model_name.lower().replace('-', '_')}.csv",
        index=False
    )

# ------------------------------------------------------------
# 3. Largest errors
# ------------------------------------------------------------

print("\n========== LARGEST ERRORS ==========")

for model_name in ["CNN-BN", "CNN-GN"]:

    subset = df[df["model"] == model_name].copy()

    worst = subset.nlargest(30, "absolute_error")

    print(f"\n--- {model_name}: TOP 30 ---")

    print(
        worst[
            [
                "validation_index",
                "target_count",
                "predicted_count",
                "absolute_error",
                "error",
            ]
        ].round(4).to_string(index=False)
    )

    worst.to_csv(
        OUTPUT_DIR /
        f"worst_errors_{model_name.lower().replace('-', '_')}.csv",
        index=False
    )

# ------------------------------------------------------------
# 4. Overestimation and underestimation
# ------------------------------------------------------------

print("\n========== ERROR DIRECTION ==========")

direction_rows = []

for model_name, subset in df.groupby("model"):

    over = (subset["error"] > 0).sum()
    under = (subset["error"] < 0).sum()
    exact = (subset["error"] == 0).sum()

    row = {
        "model": model_name,
        "overestimations": int(over),
        "underestimations": int(under),
        "exact_predictions": int(exact),
        "overestimation_rate": over / len(subset),
        "underestimation_rate": under / len(subset),
    }

    direction_rows.append(row)

    print(row)

pd.DataFrame(direction_rows).to_csv(
    OUTPUT_DIR / "error_direction.csv",
    index=False
)

# ------------------------------------------------------------
# 5. Save global analysis
# ------------------------------------------------------------

print("\nSaved analysis files in:")
print(OUTPUT_DIR)

print("\nERROR ANALYSIS COMPLETED.")
