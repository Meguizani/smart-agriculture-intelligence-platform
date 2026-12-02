from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts" / "ml"))

from datasets.mtc_density_dataset import MTCDensityDataset
from models.mtc_cnn import MTCDensityCNN, count_from_density

torch.set_num_threads(4)

DEVICE = torch.device("cpu")

CHECKPOINTS = {
    "Random": "checkpoints/mtc_uav/sampling/random.pth",
    "Balanced": "checkpoints/mtc_uav/sampling/balanced.pth",
    "Balanced_Recalibrated": "checkpoints/mtc_uav/sampling/balanced_recalibrated.pth",
}

dataset = MTCDensityDataset(split="val")

rng = np.random.default_rng(42)
indices = rng.choice(
    len(dataset),
    size=1000,
    replace=False
).tolist()

loader = DataLoader(
    Subset(dataset, indices),
    batch_size=2,
    shuffle=False,
    num_workers=0
)

all_results = []
targets_reference = None

for name, checkpoint in CHECKPOINTS.items():

    print(f"\n========== {name.upper()} ==========")

    model = MTCDensityCNN().to(DEVICE)

    state = torch.load(
        ROOT / checkpoint,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    targets = []
    predictions = []

    with torch.no_grad():
        for images, densities, counts in loader:
            output = model(images.to(DEVICE))
            predicted_counts = count_from_density(output)

            targets.extend(counts.numpy().tolist())
            predictions.extend(
                predicted_counts.cpu().numpy().tolist()
            )

    targets = np.asarray(targets)
    predictions = np.asarray(predictions)

    if targets_reference is None:
        targets_reference = targets.copy()
    else:
        assert np.array_equal(targets_reference, targets)

    errors = predictions - targets

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"Prediction mean: {predictions.mean():.4f}")
    print(f"Prediction std: {predictions.std():.4f}")
    print(f"Prediction max: {predictions.max():.4f}")
    print(f"Predictions > 20: {(predictions > 20).sum()}")

    groups = pd.cut(
        targets,
        bins=[-1, 0, 2, 5, 10, 20],
        labels=["0", "1-2", "3-5", "6-10", "11-17"]
    )

    for group in groups.categories:
        mask = np.asarray(groups == group)
        if mask.any():
            group_mae = np.mean(np.abs(errors[mask]))
            print(f"Group {group:6s} MAE: {group_mae:.4f}")

    for i in range(len(targets)):
        all_results.append({
            "model": name,
            "true_count": targets[i],
            "prediction": predictions[i]
        })

    del model, state

output = pd.DataFrame(all_results)

output.to_csv(
    ROOT / "reports/mtc_sampling/three_models_comparison.csv",
    index=False
)

print("\nResults saved:")
print("reports/mtc_sampling/three_models_comparison.csv")
