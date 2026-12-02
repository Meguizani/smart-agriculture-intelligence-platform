from pathlib import Path
import sys
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts" / "ml"))

from datasets.mtc_density_dataset import MTCDensityDataset
from models.mtc_cnn import MTCDensityCNN, count_from_density


# Configuration
SEED = 42
BATCH_SIZE = 2
NUM_THREADS = 4
DEVICE = torch.device("cpu")

CHECKPOINTS = {
    "Random": ROOT / "checkpoints/mtc_uav/sampling/random.pth",
    "Balanced": ROOT / "checkpoints/mtc_uav/sampling/balanced.pth",
}

torch.set_num_threads(NUM_THREADS)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def get_predictions(model, loader, mode):
    if mode == "eval":
        model.eval()
    else:
        model.train()

    predictions = []
    targets = []

    with torch.no_grad():
        for images, densities, counts in loader:
            images = images.to(DEVICE)

            predicted_density = model(images)
            predicted_counts = count_from_density(predicted_density)

            predictions.extend(
                predicted_counts.cpu().numpy().tolist()
            )
            targets.extend(counts.numpy().tolist())

    return np.asarray(targets), np.asarray(predictions)


def report(name, targets, predictions):
    errors = predictions - targets

    print(f"\n{name}")
    print(f"Prediction mean : {predictions.mean():.4f}")
    print(f"Prediction std  : {predictions.std():.4f}")
    print(f"Prediction min  : {predictions.min():.4f}")
    print(f"Prediction max  : {predictions.max():.4f}")
    print(f"MAE             : {np.mean(np.abs(errors)):.4f}")
    print(f"RMSE            : {np.sqrt(np.mean(errors ** 2)):.4f}")
    print(f"Predictions > 20: {np.sum(predictions > 20)}")
    print(f"Predictions > 50: {np.sum(predictions > 50)}")

    indices = np.argsort(predictions)[-5:][::-1]

    print("\nTop 5 predictions:")
    for i in indices:
        print(
            f"Index={i:4d} | "
            f"True={targets[i]:5.1f} | "
            f"Predicted={predictions[i]:10.4f}"
        )


print("\n========== LOADING VALIDATION DATA ==========")

dataset = MTCDensityDataset(split="val")

rng = np.random.default_rng(SEED)
indices = rng.choice(
    len(dataset),
    size=1000,
    replace=False
).tolist()

loader = DataLoader(
    Subset(dataset, indices),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Validation patches:", len(indices))


for model_name, checkpoint_path in CHECKPOINTS.items():

    print("\n" + "=" * 55)
    print(f"MODEL: {model_name.upper()}")
    print("=" * 55)

    if not checkpoint_path.exists():
        print("Checkpoint introuvable:", checkpoint_path)
        continue

    model = MTCDensityCNN().to(DEVICE)

    state = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)

    targets_eval, predictions_eval = get_predictions(
        model, loader, "eval"
    )

    report(
        "EVAL MODE (running statistics)",
        targets_eval,
        predictions_eval
    )

    targets_train, predictions_train = get_predictions(
        model, loader, "train"
    )

    report(
        "TRAIN MODE (batch statistics)",
        targets_train,
        predictions_train
    )

    difference = np.abs(
        predictions_eval - predictions_train
    )

    print("\n========== MODE DIFFERENCE ==========")
    print("Mean absolute difference:", round(difference.mean(), 4))
    print("Maximum difference:", round(difference.max(), 4))
    print("Predictions differing by > 1:", int((difference > 1).sum()))
    print("Predictions differing by > 5:", int((difference > 5).sum()))

    del model, state

print("\n========== DIAGNOSTIC COMPLETED ==========")
