from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path.cwd()

INPUT = ROOT / "reports/mtc_dual_head_sampling/dual_branch_evaluation.csv"
OUTPUT_DIR = ROOT / "reports/mtc_dual_head_sampling/calibration"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# --------------------------------------------------
# Load data
# --------------------------------------------------

df = pd.read_csv(INPUT)

X = df[["density_sum"]].to_numpy()
y = df["target"].to_numpy()

indices = np.arange(len(df))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.30,
    random_state=RANDOM_STATE
)

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]


# --------------------------------------------------
# Define calibration models
# --------------------------------------------------

models = {}

# Linear regression: unconstrained slope
models["linear"] = LinearRegression()

# Linear regression: non-negative slope
models["positive_linear"] = LinearRegression(positive=True)

for model in models.values():
    model.fit(X_train, y_train)


# --------------------------------------------------
# Predictions
# --------------------------------------------------

predictions = {
    "direct": X_test.ravel(),
    "mean_baseline": np.full(
        len(y_test), y_train.mean()
    )
}

for name, model in models.items():
    predictions[name] = np.maximum(
        model.predict(X_test),
        0
    )


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "Bias": np.mean(y_pred - y_true),
        "Prediction_std": np.std(y_pred),
        "Correlation": np.corrcoef(y_true, y_pred)[0, 1]
    }


results = []

print("\n========== CALIBRATION RESULTS ==========")
print("Training samples:", len(train_idx))
print("Evaluation samples:", len(test_idx))

for name, pred in predictions.items():

    metrics = evaluate(y_test, pred)

    results.append({
        "method": name,
        **metrics
    })

    print(f"\n{name.upper()}")

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


# --------------------------------------------------
# Model coefficients
# --------------------------------------------------

print("\n========== CALIBRATION COEFFICIENTS ==========")

for name, model in models.items():
    print(
        f"{name}: "
        f"slope={model.coef_[0]:.6f}, "
        f"intercept={model.intercept_:.6f}"
    )


# --------------------------------------------------
# Save results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_path = OUTPUT_DIR / "calibration_metrics.csv"
results_df.to_csv(results_path, index=False)

prediction_df = pd.DataFrame({
    "target": y_test,
    "density_sum": X_test.ravel(),
    **predictions
})

prediction_path = OUTPUT_DIR / "calibration_predictions.csv"
prediction_df.to_csv(prediction_path, index=False)

print("\n========== SAVED FILES ==========")
print(results_path)
print(prediction_path)

print("\nCalibration completed.")
