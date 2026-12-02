from pathlib import Path
import json

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay
import numpy as np

# Paths
RESULTS = Path("results/maize_disease/resnet18")
OUTPUT = Path("reports/ai_crop_intelligence/resnet18")
OUTPUT.mkdir(parents=True, exist_ok=True)

HISTORY_FILE = RESULTS / "training_history.csv"
EVALUATION_FILE = RESULTS / "evaluation.json"

# Verify source files
for path in [HISTORY_FILE, EVALUATION_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

history = pd.read_csv(HISTORY_FILE)

with EVALUATION_FILE.open() as f:
    evaluation = json.load(f)

sns.set_theme(style="whitegrid", context="notebook")

# 1. Training and Validation Accuracy
plt.figure(figsize=(9, 5))
plt.plot(history["epoch"], history["train_accuracy"],
         marker="o", label="Training Accuracy")
plt.plot(history["epoch"], history["val_accuracy"],
         marker="s", label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("ResNet18 - Training and Validation Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT / "01_accuracy_curves.png", dpi=300)
plt.close()

# 2. Training and Validation Loss
plt.figure(figsize=(9, 5))
plt.plot(history["epoch"], history["train_loss"],
         marker="o", label="Training Loss")
plt.plot(history["epoch"], history["val_loss"],
         marker="s", label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ResNet18 - Training and Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT / "02_loss_curves.png", dpi=300)
plt.close()

# 3. Normalized Confusion Matrix
class_names = evaluation["class_names"]
matrix = np.array(evaluation["confusion_matrix"])

row_sums = matrix.sum(axis=1, keepdims=True)
normalized_matrix = np.divide(
    matrix,
    row_sums,
    out=np.zeros_like(matrix, dtype=float),
    where=row_sums != 0
)

plt.figure(figsize=(9, 7))
sns.heatmap(
    normalized_matrix,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    vmin=0,
    vmax=1
)
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("ResNet18 - Normalized Confusion Matrix")
plt.xticks(rotation=30, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(OUTPUT / "03_normalized_confusion_matrix.png", dpi=300)
plt.close()

# 4. F1-score by class
report = evaluation["classification_report"]

f1_scores = [
    report[name]["f1-score"] for name in class_names
]

plt.figure(figsize=(9, 5))
bars = plt.bar(class_names, f1_scores)

plt.ylim(0, 1.05)
plt.ylabel("F1-score")
plt.xlabel("Maize Disease Class")
plt.title("ResNet18 - F1-score by Class")
plt.xticks(rotation=25, ha="right")

for bar, score in zip(bars, f1_scores):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        score + 0.02,
        f"{score:.3f}",
        ha="center"
    )

plt.tight_layout()
plt.savefig(OUTPUT / "04_f1_score_by_class.png", dpi=300)
plt.close()

# 5. Classification Metrics
metrics = {
    "Accuracy": evaluation["test_accuracy"],
    "Macro Precision": evaluation["test_precision_macro"],
    "Macro Recall": evaluation["test_recall_macro"],
    "Macro F1-score": evaluation["test_f1_macro"],
}

plt.figure(figsize=(9, 5))
bars = plt.bar(metrics.keys(), metrics.values())

plt.ylim(0, 1.05)
plt.ylabel("Score")
plt.title("ResNet18 - Overall Test Performance")

for bar, score in zip(bars, metrics.values()):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        score + 0.02,
        f"{score:.3f}",
        ha="center"
    )

plt.tight_layout()
plt.savefig(OUTPUT / "05_overall_metrics.png", dpi=300)
plt.close()

# Save metrics summary
summary = {
    "architecture": evaluation["architecture"],
    "test_accuracy": evaluation["test_accuracy"],
    "test_precision_macro": evaluation["test_precision_macro"],
    "test_recall_macro": evaluation["test_recall_macro"],
    "test_f1_macro": evaluation["test_f1_macro"],
    "best_validation_macro_f1":
        evaluation["best_validation_macro_f1"],
    "test_images": evaluation["test_images"],
}

with (OUTPUT / "metrics_summary.json").open("w") as f:
    json.dump(summary, f, indent=4)

print("\n===== VISUALIZATION COMPLETED =====")
for path in sorted(OUTPUT.glob("*.png")):
    print(f"Created: {path}")

print(f"\nAll figures saved in: {OUTPUT}")
