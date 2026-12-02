import numpy as np
import pandas as pd
import torch

from pathlib import Path
import sys

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts/ml"))
sys.path.insert(0, str(ROOT / "scripts/ml/models"))

from datasets.mtc_density_dataset import MTCDensityDataset
from mtc_dual_head import MTCDualHeadCNN

from torch.utils.data import DataLoader, Subset

torch.set_num_threads(4)

SEED = 42
DEVICE = torch.device("cpu")

dataset = MTCDensityDataset(split="val")

indices = np.random.default_rng(SEED).choice(
    len(dataset), 1000, replace=False
).tolist()

loader = DataLoader(
    Subset(dataset, indices),
    batch_size=2,
    shuffle=False,
    num_workers=0
)

checkpoint_path = (
    ROOT / "checkpoints/mtc_uav/dual_head_sampling/dual_random.pth"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=True
)

model = MTCDualHeadCNN().to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

targets = []
count_predictions = []
density_predictions = []

with torch.no_grad():
    for images, densities, counts in loader:
        predicted_density, predicted_count = model(images)

        density_sum = predicted_density.sum(
            dim=(1, 2, 3)
        )

        targets.extend(counts.numpy())
        count_predictions.extend(predicted_count.numpy())
        density_predictions.extend(density_sum.numpy())

df = pd.DataFrame({
    "target": targets,
    "count_head": count_predictions,
    "density_sum": density_predictions
})

def metrics(y_true, y_pred):
    errors = y_pred - y_true

    return {
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2)),
        "Bias": np.mean(errors),
        "Prediction_std": np.std(y_pred),
        "Correlation": np.corrcoef(y_true, y_pred)[0, 1]
    }

print("\n===== GLOBAL PERFORMANCE =====")

for name in ["count_head", "density_sum"]:
    result = metrics(
        df["target"].to_numpy(),
        df[name].to_numpy()
    )

    print(f"\n{name.upper()}")

    for key, value in result.items():
        print(f"{key}: {value:.4f}")

df["group"] = pd.cut(
    df["target"],
    bins=[-1, 0, 2, 5, 10, 20],
    labels=["0", "1-2", "3-5", "6-10", "11-20"]
)

print("\n===== PERFORMANCE BY COUNT GROUP =====")

for name in ["count_head", "density_sum"]:
    print(f"\n--- {name.upper()} ---")

    result = df.groupby(
        "group", observed=False
    ).apply(
        lambda g: pd.Series({
            "N": len(g),
            "Target_mean": g["target"].mean(),
            "Prediction_mean": g[name].mean(),
            "MAE": np.mean(np.abs(g[name] - g["target"]))
        }),
        include_groups=False
    )

    print(result.round(4).to_string())

output = ROOT / "reports/mtc_dual_head_sampling/dual_branch_evaluation.csv"
df.to_csv(output, index=False)

print("\nSaved:", output)
