from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path("results/maize_disease/resnet18")
FT = Path("results/maize_disease/resnet18_finetune")
OUT = Path("reports/ai_crop_intelligence/comparison")
OUT.mkdir(parents=True, exist_ok=True)

# Load experimental results
with (BASE / "evaluation.json").open() as f:
    baseline = json.load(f)

with (FT / "evaluation.json").open() as f:
    finetune = json.load(f)

history_a = pd.read_csv(BASE / "training_history.csv")
history_b = pd.read_csv(FT / "training_history.csv")

# Verify comparable test sets and classes
assert baseline["test_images"] == finetune["test_images"]
assert baseline["class_names"] == finetune["class_names"]

classes = baseline["class_names"]

# --------------------------------------------------
# 1. Overall metrics comparison
# --------------------------------------------------

metrics = ["Accuracy", "Precision", "Recall", "Macro F1"]

values_a = [
    baseline["test_accuracy"],
    baseline["test_precision_macro"],
    baseline["test_recall_macro"],
    baseline["test_f1_macro"],
]

values_b = [
    finetune["test_accuracy"],
    finetune["test_precision_macro"],
    finetune["test_recall_macro"],
    finetune["test_f1_macro"],
]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

bars_a = ax.bar(x - width/2, values_a, width, label="Baseline A")
bars_b = ax.bar(x + width/2, values_b, width, label="Fine-tuning B")

ax.set_ylabel("Score")
ax.set_title("ResNet18: Overall Test Metrics Comparison")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1.08)
ax.legend()

ax.bar_label(bars_a, fmt="%.3f", padding=3)
ax.bar_label(bars_b, fmt="%.3f", padding=3)

fig.tight_layout()
fig.savefig(OUT / "01_overall_metrics_comparison.png", dpi=300)
plt.close(fig)

# --------------------------------------------------
# 2. Per-class F1 comparison
# --------------------------------------------------

report_a = baseline["classification_report"]
report_b = finetune["classification_report"]

f1_a = [report_a[c]["f1-score"] for c in classes]
f1_b = [report_b[c]["f1-score"] for c in classes]

fig, ax = plt.subplots(figsize=(11, 6))

bars_a = ax.bar(x - width/2, f1_a, width, label="Baseline A")
bars_b = ax.bar(x + width/2, f1_b, width, label="Fine-tuning B")

ax.set_ylabel("F1-score")
ax.set_title("ResNet18: Per-Class F1-score Comparison")
ax.set_xticks(x)
ax.set_xticklabels(classes, rotation=20, ha="right")
ax.set_ylim(0, 1.08)
ax.legend()

ax.bar_label(bars_a, fmt="%.3f", padding=3)
ax.bar_label(bars_b, fmt="%.3f", padding=3)

fig.tight_layout()
fig.savefig(OUT / "02_per_class_f1_comparison.png", dpi=300)
plt.close(fig)

# --------------------------------------------------
# 3. Confusion matrices comparison
# --------------------------------------------------

matrices = [
    np.array(baseline["confusion_matrix"]),
    np.array(finetune["confusion_matrix"])
]

titles = ["Baseline A", "Fine-tuning B"]

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

for ax, matrix, title in zip(axes, matrices, titles):
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix, dtype=float),
        where=row_sums != 0
    )

    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)

    ax.set_title(title)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=35, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")

    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(
                j, i,
                f"{matrix[i, j]}\n({normalized[i, j]:.1%})",
                ha="center",
                va="center",
                color="white" if normalized[i, j] > 0.55 else "black",
                fontsize=9
            )

fig.colorbar(image, ax=axes, label="Normalized proportion")
fig.suptitle("ResNet18: Confusion Matrices Comparison")
fig.tight_layout()
fig.savefig(OUT / "03_confusion_matrices_comparison.png", dpi=300)
plt.close(fig)

# --------------------------------------------------
# 4. Validation Macro F1 evolution
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(
    history_a["epoch"],
    history_a["val_macro_f1"],
    marker="o",
    label="Baseline A"
)

ax.plot(
    history_b["epoch"],
    history_b["val_macro_f1"],
    marker="s",
    label="Fine-tuning B"
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Validation Macro F1")
ax.set_title("ResNet18: Validation Macro F1 Evolution")
ax.legend()
ax.set_ylim(0, 1.05)

fig.tight_layout()
fig.savefig(OUT / "04_validation_f1_comparison.png", dpi=300)
plt.close(fig)

# --------------------------------------------------
# 5. Export comparison CSV
# --------------------------------------------------

comparison = pd.DataFrame({
    "Metric": metrics,
    "Baseline_A": values_a,
    "Fine_tuning_B": values_b,
})

comparison["Improvement_percentage_points"] = (
    comparison["Fine_tuning_B"] - comparison["Baseline_A"]
) * 100

comparison.to_csv(
    OUT / "model_comparison.csv",
    index=False
)

# Per-class results
class_comparison = pd.DataFrame({
    "Class": classes,
    "Baseline_F1": f1_a,
    "Fine_tuning_F1": f1_b,
})

class_comparison["Improvement_percentage_points"] = (
    class_comparison["Fine_tuning_F1"]
    - class_comparison["Baseline_F1"]
) * 100

class_comparison.to_csv(
    OUT / "per_class_comparison.csv",
    index=False
)

# --------------------------------------------------
# 6. Export summary
# --------------------------------------------------

summary = {
    "experiment_A": baseline["architecture"],
    "experiment_B": finetune["architecture"],
    "test_images": baseline["test_images"],
    "same_classes": classes,
    "baseline_accuracy": baseline["test_accuracy"],
    "finetuning_accuracy": finetune["test_accuracy"],
    "baseline_macro_f1": baseline["test_f1_macro"],
    "finetuning_macro_f1": finetune["test_f1_macro"],
    "accuracy_improvement_points": (
        finetune["test_accuracy"] - baseline["test_accuracy"]
    ) * 100,
    "macro_f1_improvement_points": (
        finetune["test_f1_macro"] - baseline["test_f1_macro"]
    ) * 100,
}

with (OUT / "comparison_summary.json").open("w") as f:
    json.dump(summary, f, indent=4)

print("\n===== COMPARISON COMPLETED =====")

for file in sorted(OUT.iterdir()):
    print(file)

print("\n===== MAIN RESULTS =====")
print(comparison.to_string(index=False))
print("\n===== PER-CLASS F1 =====")
print(class_comparison.to_string(index=False))
