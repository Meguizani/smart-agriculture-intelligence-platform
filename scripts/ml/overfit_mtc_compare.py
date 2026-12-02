from pathlib import Path
import sys
import math
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset
from torchvision.models import resnet18, ResNet18_Weights

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts" / "ml"))

from datasets.mtc_density_dataset import MTCDensityDataset
from models.mtc_cnn import MTCDensityCNN, count_from_density


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SEED = 42
BATCH_SIZE = 2
EPOCHS = 100
THREADS = 4
DEVICE = torch.device("cpu")

TARGET_COUNTS = [0, 1, 2, 3, 5, 7, 10, 17]

PATCHES = [
    ("DJI_0777 (2).JPG", "x3072_y3136"),
    ("DJI_0108 (2).JPG", "x3072_y2688"),
    ("DJI_0073 (2).JPG", "x2688_y1920"),
    ("DJI_0472.JPG", "x1920_y0"),
    ("DJI_0352.JPG", "x768_y768"),
    ("DJI_0607.JPG", "x0_y0"),
    ("DJI_0592.JPG", "x2688_y3072"),
    ("DJI_0627.JPG", "x3456_y2688"),
]

OUTPUT_DIR = ROOT / "reports" / "mtc_overfit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_DIR = ROOT / "checkpoints" / "mtc_uav"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.set_num_threads(THREADS)


# --------------------------------------------------
# DATA
# --------------------------------------------------

print("\n========== LOADING DATA ==========")

dataset = MTCDensityDataset(split="train")

selected_indices = []

for filename, patch_id in PATCHES:
    matches = dataset.manifest[
        (dataset.manifest["filename"] == filename)
        & (dataset.manifest["patch_id"] == patch_id)
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Patch not found or duplicated: {filename}, {patch_id}"
        )

    selected_indices.append(int(matches.index[0]))

subset = Subset(dataset, selected_indices)

loader = DataLoader(
    subset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    drop_last=False
)

# Keep a deterministic loader for evaluation.
eval_loader = DataLoader(
    subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

images, densities, counts = next(iter(eval_loader))

print("Selected patches:", len(subset))
print("Expected counts:", TARGET_COUNTS)
print("First batch:", images.shape)
print("Device:", DEVICE)


# --------------------------------------------------
# COMMON UTILITIES
# --------------------------------------------------

def initialize_density_head(layer, mean_count):
    # Mean density per pixel, calibrated to the average count.
    mean_density = mean_count / (128 * 128)
    bias = math.log(math.expm1(mean_density))

    nn.init.normal_(layer.weight, mean=0.0, std=0.001)
    nn.init.constant_(layer.bias, bias)


def density_loss(prediction, target):
    return F.mse_loss(prediction, target) * (128 * 128)


def evaluate(model):
    model.eval()

    predictions = []
    targets = []

    with torch.no_grad():
        for images, densities, counts in eval_loader:
            images = images.to(DEVICE)
            counts = counts.to(DEVICE)

            predicted_density = model(images)
            predicted_counts = count_from_density(predicted_density)

            predictions.extend(predicted_counts.cpu().tolist())
            targets.extend(counts.cpu().tolist())

    errors = np.array(predictions) - np.array(targets)

    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "predictions": predictions,
        "targets": targets,
    }


# --------------------------------------------------
# MODEL 1: CUSTOM CNN
# --------------------------------------------------

def build_cnn(mean_count):
    model = MTCDensityCNN()

    final_conv = model.regression[1]
    initialize_density_head(final_conv, mean_count)

    return model.to(DEVICE)


# --------------------------------------------------
# MODEL 2: RESNET18 + DENSITY DECODER
# --------------------------------------------------

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = F.interpolate(
            x, scale_factor=2,
            mode="bilinear", align_corners=False
        )
        return self.block(x)


class ResNet18Density(nn.Module):
    def __init__(self, mean_count):
        super().__init__()

        self.backbone = resnet18(
            weights=ResNet18_Weights.DEFAULT
        )

        # Freeze the early layers; fine-tune layer3 and layer4.
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        for parameter in self.backbone.layer3.parameters():
            parameter.requires_grad = True

        for parameter in self.backbone.layer4.parameters():
            parameter.requires_grad = True

        self.decoder = nn.Sequential(
            DecoderBlock(512, 128),  # 16 -> 32
            DecoderBlock(128, 64),   # 32 -> 64
            DecoderBlock(64, 32),    # 64 -> 128
        )

        self.output = nn.Conv2d(32, 1, kernel_size=1)
        initialize_density_head(self.output, mean_count)
        self.activation = nn.Softplus()

        # ImageNet normalization.
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def train(self, mode=True):
        super().train(mode)

        # Keep frozen BatchNorm layers in evaluation mode.
        self.backbone.conv1.eval()
        self.backbone.bn1.eval()
        self.backbone.layer1.eval()
        self.backbone.layer2.eval()

        return self

    def forward(self, x):
        x = (x - self.mean) / self.std

        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        x = self.decoder(x)
        return self.activation(self.output(x))


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

def train_model(name, model, learning_rate):
    print(f"\n========== TRAINING {name} ==========")

    model.train()

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate
    )

    best_mae = float("inf")
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()

        epoch_losses = []
        epoch_count_losses = []

        for images, densities, counts in loader:
            images = images.to(DEVICE)
            densities = densities.to(DEVICE)
            counts = counts.to(DEVICE)

            # Preserve total count when reducing 512x512 -> 128x128.
            targets = F.avg_pool2d(densities, 4) * 16

            optimizer.zero_grad(set_to_none=True)

            predicted_density = model(images)
            predicted_counts = count_from_density(predicted_density)

            d_loss = density_loss(predicted_density, targets)
            c_loss = F.smooth_l1_loss(predicted_counts, counts)

            loss = d_loss + c_loss

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {name}")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=5.0
            )

            optimizer.step()

            epoch_losses.append(loss.item())
            epoch_count_losses.append(c_loss.item())

        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            metrics = evaluate(model)

            print(
                f"Epoch {epoch:02d}/{EPOCHS} | "
                f"Loss={np.mean(epoch_losses):.5f} | "
                f"CountLoss={np.mean(epoch_count_losses):.5f} | "
                f"MAE={metrics['mae']:.4f} | "
                f"RMSE={metrics['rmse']:.4f}"
            )

            if metrics["mae"] < best_mae:
                best_mae = metrics["mae"]
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

    if best_state is not None:
        model.load_state_dict(best_state)

    final_metrics = evaluate(model)

    checkpoint_path = CHECKPOINT_DIR / f"{name.lower()}_overfit8.pth"
    torch.save(model.state_dict(), checkpoint_path)

    return final_metrics, checkpoint_path


# --------------------------------------------------
# RUN EXPERIMENT
# --------------------------------------------------

mean_count = float(np.mean(TARGET_COUNTS))

print("\nMean count:", mean_count)

cnn = build_cnn(mean_count)
cnn_metrics, cnn_checkpoint = train_model(
    "CNN", cnn, learning_rate=5e-4
)

del cnn
if torch.cuda.is_available():
    torch.cuda.empty_cache()

resnet_model = ResNet18Density(mean_count)
resnet_metrics, resnet_checkpoint = train_model(
    "RESNET18", resnet_model, learning_rate=1e-4
)


# --------------------------------------------------
# COMPARISON
# --------------------------------------------------

results = []

for name, metrics, checkpoint in [
    ("CNN", cnn_metrics, cnn_checkpoint),
    ("ResNet18", resnet_metrics, resnet_checkpoint),
]:
    for i, (target, prediction) in enumerate(
        zip(metrics["targets"], metrics["predictions"])
    ):
        results.append({
            "model": name,
            "patch": i + 1,
            "true_count": target,
            "predicted_count": prediction,
            "absolute_error": abs(target - prediction),
        })

results_df = pd.DataFrame(results)
results_df.to_csv(OUTPUT_DIR / "predictions.csv", index=False)

summary = pd.DataFrame([
    {
        "model": "CNN",
        "MAE": cnn_metrics["mae"],
        "RMSE": cnn_metrics["rmse"],
        "checkpoint": str(cnn_checkpoint),
    },
    {
        "model": "ResNet18",
        "MAE": resnet_metrics["mae"],
        "RMSE": resnet_metrics["rmse"],
        "checkpoint": str(resnet_checkpoint),
    },
])

summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)

print("\n========== FINAL COMPARISON ==========")
print(summary.to_string(index=False))

print("\n========== PATCH PREDICTIONS ==========")
print(results_df.to_string(index=False))

print("\nResults saved in:", OUTPUT_DIR)
