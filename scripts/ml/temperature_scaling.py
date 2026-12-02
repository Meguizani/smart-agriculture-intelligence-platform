
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss, accuracy_score

ROOT = Path("data/processed/maize_disease/grouped_v1")
MODEL_PATH = Path("results/maize_disease/resnet18_finetune/best_model.pth")
OUTPUT = Path("results/maize_disease/resnet18_finetune/calibration")

OUTPUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
BATCH_SIZE = 32
IMAGE_SIZE = 224

weights = ResNet18_Weights.DEFAULT

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=weights.transforms().mean,
        std=weights.transforms().std
    )
])

train_dataset = datasets.ImageFolder(ROOT / "train")
val_dataset = datasets.ImageFolder(ROOT / "val", transform=transform)
test_dataset = datasets.ImageFolder(ROOT / "test", transform=transform)

classes = train_dataset.classes
assert val_dataset.class_to_idx == train_dataset.class_to_idx
assert test_dataset.class_to_idx == train_dataset.class_to_idx

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

if "model_state_dict" in checkpoint:
    checkpoint = checkpoint["model_state_dict"]
elif "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]

model.load_state_dict(checkpoint)
model.to(DEVICE)
model.eval()

def collect_logits(dataset):
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    all_logits = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(DEVICE))
            all_logits.append(logits.cpu())
            all_labels.append(labels)

    return (
        torch.cat(all_logits),
        torch.cat(all_labels)
    )

val_logits, val_labels = collect_logits(val_dataset)
test_logits, test_labels = collect_logits(test_dataset)

def fit_temperature(logits, labels):
    logits = logits.double()
    labels = labels.long()

    def objective(log_temperature):
        temperature = np.exp(log_temperature)
        loss = nn.functional.cross_entropy(
            logits / temperature,
            labels
        )
        return loss.item()

    result = minimize_scalar(
        objective,
        bounds=(-3, 3),
        method="bounded"
    )

    return float(np.exp(result.x))

temperature = fit_temperature(val_logits, val_labels)

def metrics(logits, labels, temperature):
    probabilities = torch.softmax(
        logits.double() / temperature,
        dim=1
    ).numpy()

    labels_np = labels.numpy()
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = predictions == labels_np

    onehot = np.eye(len(classes))[labels_np]

    brier = np.mean(
        np.sum((probabilities - onehot) ** 2, axis=1)
    )

    nll = log_loss(
        labels_np,
        probabilities,
        labels=np.arange(len(classes))
    )

    ece = 0.0
    edges = np.linspace(0, 1, 11)

    for i in range(10):
        if i == 9:
            mask = (confidence >= edges[i]) & (confidence <= edges[i + 1])
        else:
            mask = (confidence >= edges[i]) & (confidence < edges[i + 1])

        if mask.any():
            ece += mask.mean() * abs(
                correct[mask].mean() -
                confidence[mask].mean()
            )

    return {
        "accuracy": float(accuracy_score(labels_np, predictions)),
        "ece": float(ece),
        "brier": float(brier),
        "nll": float(nll),
        "mean_confidence": float(confidence.mean())
    }

before = metrics(test_logits, test_labels, 1.0)
after = metrics(test_logits, test_labels, temperature)

results = {
    "temperature": temperature,
    "calibration_dataset": "validation",
    "evaluation_dataset": "test",
    "before": before,
    "after": after
}

with open(OUTPUT / "temperature_scaling_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n=== TEMPERATURE SCALING ===")
print(f"Optimal temperature: {temperature:.4f}")

print("\n=== TEST BEFORE CALIBRATION ===")
for key, value in before.items():
    print(f"{key}: {value:.4f}")

print("\n=== TEST AFTER CALIBRATION ===")
for key, value in after.items():
    print(f"{key}: {value:.4f}")

print("\nResults saved:", OUTPUT / "temperature_scaling_results.json")
