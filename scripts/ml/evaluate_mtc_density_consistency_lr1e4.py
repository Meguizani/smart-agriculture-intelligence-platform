from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, Subset

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "scripts/ml"))
sys.path.insert(0, str(ROOT / "scripts/ml/models"))

from datasets.mtc_density_dataset import MTCDensityDataset
from mtc_density_only import MTCDensityOnlyCNN


SEED = 42
VAL_SAMPLES = 1000
BATCH_SIZE = 2

DEVICE = torch.device("cpu")
torch.set_num_threads(4)

CHECKPOINT = (
    ROOT / "checkpoints/mtc_uav/density_consistency_lr1e4/"
    "density_consistency_lr1e4_best.pth"
)

OUTPUT_DIR = ROOT / "reports/mtc_density_consistency_lr1e4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("========== CHECKPOINT RECOVERY ==========")

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    print("Best step:", checkpoint["best_step"])
    print("Stored best MAE:", checkpoint["best_mae"])

    val_dataset = MTCDensityDataset(split="val")

    val_indices = np.random.default_rng(SEED).choice(
        len(val_dataset),
        VAL_SAMPLES,
        replace=False
    ).tolist()

    val_loader = DataLoader(
        Subset(val_dataset, val_indices),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Validation samples:", len(val_indices))

    model = MTCDensityOnlyCNN().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    targets = []
    predictions = []

    print("\n========== EVALUATION ==========")

    with torch.inference_mode():
        for batch_idx, (images, densities, counts) in enumerate(val_loader):
            images = images.to(DEVICE)

            predicted_density = model(images)

            predicted_counts = predicted_density.sum(
                dim=(1, 2, 3)
            )

            targets.extend(counts.numpy().tolist())
            predictions.extend(predicted_counts.cpu().numpy().tolist())

            if (batch_idx + 1) % 100 == 0:
                print(f"Processed {(batch_idx + 1) * BATCH_SIZE}/1000")

    targets = np.asarray(targets)
    predictions = np.asarray(predictions)

    errors = predictions - targets

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    bias = float(np.mean(errors))
    correlation = float(np.corrcoef(targets, predictions)[0, 1])

    print("\n========== FINAL METRICS ==========")
    print(f"Best step: {checkpoint['best_step']}")
    print(f"MAE: {mae:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"Bias: {bias:.6f}")
    print(f"Prediction mean: {predictions.mean():.6f}")
    print(f"Prediction std: {predictions.std():.6f}")
    print(f"Correlation: {correlation:.6f}")

    predictions_df = pd.DataFrame({
        "validation_index": val_indices,
        "target": targets,
        "prediction": predictions,
        "absolute_error": np.abs(errors)
    })

    predictions_df.to_csv(
        OUTPUT_DIR / "density_consistency_predictions.csv",
        index=False
    )

    summary = {
        "model": "Density-Driven CNN with Count Consistency",
        "learning_rate": 1e-4,
        "best_step": checkpoint["best_step"],
        "MAE": mae,
        "RMSE": rmse,
        "Bias": bias,
        "Prediction_mean": float(predictions.mean()),
        "Prediction_std": float(predictions.std()),
        "Correlation": correlation,
        "density_weight": checkpoint["density_weight"],
        "consistency_weight": checkpoint["consistency_weight"]
    }

    pd.DataFrame([summary]).to_csv(
        OUTPUT_DIR / "density_consistency_summary.csv",
        index=False
    )

    print("\nFiles saved:")
    print(OUTPUT_DIR / "density_consistency_predictions.csv")
    print(OUTPUT_DIR / "density_consistency_summary.csv")


if __name__ == "__main__":
    main()
