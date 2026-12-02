
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path("results/maize_disease/resnet18_finetune")

CSV = BASE / "error_analysis/test_predictions.csv"
RESULTS = BASE / "calibration/temperature_scaling_results.json"

OUTPUT = BASE / "calibration"

classes = [
    "Common_Rust",
    "Gray_Leaf_Spot",
    "Healthy",
    "Northern_Leaf_Blight",
]

df = pd.read_csv(CSV)

with open(RESULTS) as f:
    calibration_results = json.load(f)

temperature = calibration_results["temperature"]

prob_cols = [f"prob_{c}" for c in classes]
probabilities = df[prob_cols].to_numpy(dtype=float)

# Normalize original probabilities
probabilities /= probabilities.sum(axis=1, keepdims=True)

# Apply the temperature learned on validation.
# Softmax(z/T) is equivalent to normalizing p^(1/T).
calibrated = probabilities ** (1.0 / temperature)
calibrated /= calibrated.sum(axis=1, keepdims=True)

true_labels = df["true_label"].to_numpy()
true_indices = np.array([classes.index(x) for x in true_labels])

def reliability_data(probs, bins=10):
    confidence = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == true_indices).astype(float)

    edges = np.linspace(0, 1, bins + 1)
    mean_confidence = []
    accuracy = []
    counts = []

    for i in range(bins):
        if i == bins - 1:
            mask = (confidence >= edges[i]) & (confidence <= edges[i + 1])
        else:
            mask = (confidence >= edges[i]) & (confidence < edges[i + 1])

        if mask.any():
            mean_confidence.append(confidence[mask].mean())
            accuracy.append(correct[mask].mean())
            counts.append(mask.sum())

    return mean_confidence, accuracy, counts

conf_before, acc_before, count_before = reliability_data(probabilities)
conf_after, acc_after, count_after = reliability_data(calibrated)

fig, ax = plt.subplots(figsize=(9, 7))

ax.plot(
    [0, 1], [0, 1],
    linestyle="--",
    label="Perfect calibration"
)

ax.plot(
    conf_before,
    acc_before,
    marker="o",
    label="Before Temperature Scaling"
)

ax.plot(
    conf_after,
    acc_after,
    marker="s",
    label="After Temperature Scaling"
)

ax.set_xlabel("Mean predicted confidence")
ax.set_ylabel("Observed accuracy")
ax.set_title(
    f"ResNet18 Calibration Comparison (T={temperature:.4f})"
)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()

plot_path = OUTPUT / "reliability_diagram.png"
fig.savefig(plot_path, dpi=300)
plt.close(fig)

print("Calibration plot saved:", plot_path)
print("Temperature:", temperature)
print("\nBin statistics:")

for i, (conf, acc, count) in enumerate(
    zip(conf_before, acc_before, count_before)
):
    print(
        f"Before | Bin {i+1}: "
        f"confidence={conf:.4f}, "
        f"accuracy={acc:.4f}, "
        f"n={count}"
    )

print()

for i, (conf, acc, count) in enumerate(
    zip(conf_after, acc_after, count_after)
):
    print(
        f"After | Bin {i+1}: "
        f"confidence={conf:.4f}, "
        f"accuracy={acc:.4f}, "
        f"n={count}"
    )
