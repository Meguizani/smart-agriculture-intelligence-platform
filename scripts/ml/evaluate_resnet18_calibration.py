
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

CSV = Path(
    "results/maize_disease/resnet18_finetune/"
    "error_analysis/test_predictions.csv"
)

df = pd.read_csv(CSV)

classes = [
    "Common_Rust",
    "Gray_Leaf_Spot",
    "Healthy",
    "Northern_Leaf_Blight",
]

prob_cols = [f"prob_{c}" for c in classes]

y_true = df["true_label"].to_numpy()
probs = df[prob_cols].to_numpy(dtype=np.float64)

# Correct tiny rounding differences
probs = probs / probs.sum(axis=1, keepdims=True)

# Clip to avoid log(0)
EPS = 1e-15
probs = np.clip(probs, EPS, 1.0 - EPS)

# Renormalize after clipping
probs = probs / probs.sum(axis=1, keepdims=True)

pred_indices = np.argmax(probs, axis=1)
predicted = np.array(classes)[pred_indices]

correct = (y_true == predicted).astype(int)
confidence = probs.max(axis=1)

def expected_calibration_error(conf, corr, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0

    for i in range(bins):
        if i == bins - 1:
            mask = (conf >= edges[i]) & (conf <= edges[i + 1])
        else:
            mask = (conf >= edges[i]) & (conf < edges[i + 1])

        if mask.any():
            accuracy = corr[mask].mean()
            avg_confidence = conf[mask].mean()
            ece += mask.mean() * abs(accuracy - avg_confidence)

    return ece

y_onehot = np.column_stack([
    (y_true == c).astype(float)
    for c in classes
])

brier = np.mean(
    np.sum((probs - y_onehot) ** 2, axis=1)
)

nll = log_loss(y_true, probs, labels=classes)
ece = expected_calibration_error(confidence, correct)

print("\n=== VERIFIED CALIBRATION RESULTS ===")
print(f"Accuracy: {correct.mean():.4f}")
print(f"ECE:      {ece:.4f}")
print(f"Brier:    {brier:.4f}")
print(f"NLL:      {nll:.4f}")

print("\n=== CONFIDENCE ANALYSIS ===")
print(f"Mean confidence: {confidence.mean():.4f}")
print(f"Mean confidence on errors: {confidence[correct == 0].mean():.4f}")
print(f"Mean confidence on correct predictions: {confidence[correct == 1].mean():.4f}")

print("\n=== CALIBRATION BY CONFIDENCE ===")

for lower, upper in [
    (0.0, 0.5),
    (0.5, 0.7),
    (0.7, 0.9),
    (0.9, 1.0)
]:
    mask = (confidence >= lower) & (confidence < upper)

    if mask.any():
        print(
            f"{lower:.1f}-{upper:.1f}: "
            f"{mask.sum()} images | "
            f"accuracy={correct[mask].mean():.4f} | "
            f"confidence={confidence[mask].mean():.4f}"
        )

