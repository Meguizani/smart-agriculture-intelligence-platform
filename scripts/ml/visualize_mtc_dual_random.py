from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "scripts/ml"))
sys.path.insert(0, str(ROOT / "scripts/ml/models"))

from datasets.mtc_density_dataset import MTCDensityDataset
from mtc_dual_head import MTCDualHeadCNN


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 42
VAL_SAMPLES = 1000

CHECKPOINT = ROOT / "checkpoints/mtc_uav/dual_head_sampling/dual_random.pth"
PREDICTIONS = ROOT / "reports/mtc_dual_head_sampling/dual_random_predictions.csv"
OUTPUT_DIR = ROOT / "reports/mtc_dual_head_sampling/visualizations"

DEVICE = torch.device("cpu")
torch.set_num_threads(4)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load validation dataset and predictions
# --------------------------------------------------

print("Loading validation dataset...")

dataset = MTCDensityDataset(split="val")

df = pd.read_csv(PREDICTIONS)

# Reproduce exactly the validation index sampling
val_indices = np.random.default_rng(SEED).choice(
    len(dataset), VAL_SAMPLES, replace=False
).tolist()

# Check that the CSV indices correspond to the reproduced sample
if df["validation_index"].tolist() != val_indices:
    raise RuntimeError(
        "Validation indices do not match the original sampling order."
    )

print("Validation indices verified.")
print("Number of validation predictions:", len(df))


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

print("Loading Dual Random checkpoint...")

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

model = MTCDualHeadCNN().to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Checkpoint:", CHECKPOINT)
print("Best step:", checkpoint["best_step"])
print("Best MAE:", checkpoint["best_mae"])


# --------------------------------------------------
# Select representative patches
# --------------------------------------------------

groups = {
    "0 tassel": (df["target"] == 0),
    "1-2 tassels": (df["target"] >= 1) & (df["target"] <= 2),
    "6-10 tassels": (df["target"] >= 6) & (df["target"] <= 10),
}

selected = []

for group_name, mask in groups.items():
    subset = df[mask].sort_values("absolute_error").reset_index(drop=True)

    if len(subset) == 0:
        print("WARNING: no samples for", group_name)
        continue

    # Select low, medium and high error examples
    positions = np.linspace(
        0, len(subset) - 1, min(3, len(subset))
    ).round().astype(int)

    for position in positions:
        row = subset.iloc[position]
        selected.append((group_name, row))

print("\nSelected examples:")

for group_name, row in selected:
    print(
        f"{group_name:15s} | "
        f"index={int(row.validation_index):5d} | "
        f"target={row.target:5.1f} | "
        f"prediction={row.prediction:.4f} | "
        f"error={row.absolute_error:.4f}"
    )


# --------------------------------------------------
# Generate visual comparison
# --------------------------------------------------

fig, axes = plt.subplots(
    len(selected), 3,
    figsize=(15, 4.5 * len(selected)),
    squeeze=False
)

summary_rows = []

for row_index, (group_name, row) in enumerate(selected):

    dataset_index = int(row.validation_index)

    image, density_gt, count_gt = dataset[dataset_index]

    image_batch = image.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        density_pred, count_pred = model(image_batch)

    # Apply exactly the same target transformation as training
    density_gt_low = F.avg_pool2d(
        density_gt.unsqueeze(0), 4
    ) * 16.0

    density_gt_low = density_gt_low.squeeze().numpy()
    density_pred = density_pred.squeeze().cpu().numpy()

    image_np = image.permute(1, 2, 0).numpy()

    gt_count = float(count_gt.item())
    predicted_count = float(count_pred.item())

    gt_density_sum = float(density_gt_low.sum())
    predicted_density_sum = float(density_pred.sum())

    # Same color scale for the two density maps of this patch
    vmax = max(
        float(density_gt_low.max()),
        float(density_pred.max()),
        1e-8
    )

    ax_image, ax_gt, ax_pred = axes[row_index]

    ax_image.imshow(image_np)
    ax_image.set_title(
        f"{group_name}\nOriginal image\nPatch index: {dataset_index}"
    )

    ax_gt.imshow(
        density_gt_low,
        cmap="magma",
        vmin=0,
        vmax=vmax
    )
    ax_gt.set_title(
        f"Ground Truth Density\nTrue count: {gt_count:.0f}\n"
        f"Density sum: {gt_density_sum:.3f}"
    )

    ax_pred.imshow(
        density_pred,
        cmap="magma",
        vmin=0,
        vmax=vmax
    )
    ax_pred.set_title(
        f"Predicted Density\nCount head: {predicted_count:.3f}\n"
        f"Density sum: {predicted_density_sum:.3f}"
    )

    for ax in (ax_image, ax_gt, ax_pred):
        ax.axis("off")

    summary_rows.append({
        "group": group_name,
        "validation_index": dataset_index,
        "true_count": gt_count,
        "count_head_prediction": predicted_count,
        "count_head_error": abs(predicted_count - gt_count),
        "ground_truth_density_sum": gt_density_sum,
        "predicted_density_sum": predicted_density_sum,
        "density_sum_error": abs(predicted_density_sum - gt_count),
    })

fig.suptitle(
    "MTC UAV - Dual Random: Visual Density Comparison",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.98])

figure_path = OUTPUT_DIR / "dual_random_density_comparison.png"
plt.savefig(figure_path, dpi=180, bbox_inches="tight")
plt.close(fig)


# --------------------------------------------------
# Save numerical comparison
# --------------------------------------------------

summary_df = pd.DataFrame(summary_rows)

csv_path = OUTPUT_DIR / "dual_random_visualization_metrics.csv"
summary_df.to_csv(csv_path, index=False)

print("\n===== VISUALIZATION METRICS =====")
print(summary_df.round(4).to_string(index=False))

print("\n===== OUTPUT FILES =====")
print("Figure:", figure_path)
print("Metrics:", csv_path)

print("\nVisualization completed successfully.")
