from pathlib import Path
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path("data/processed/maize_disease/grouped_v1")
OUTPUT = Path("results/maize_disease/resnet18_finetune")

BATCH_SIZE = 32
EPOCHS = 10
BACKBONE_LR = 1e-5
CLASSIFIER_LR = 1e-4
IMAGE_SIZE = 224
SEED = 42

DEVICE = torch.device("cpu")

torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(8)

OUTPUT.mkdir(parents=True, exist_ok=True)

# ==================================================
# TRANSFORMATIONS
# Same transformations as baseline
# ==================================================

weights = ResNet18_Weights.DEFAULT

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=weights.transforms().mean,
        std=weights.transforms().std
    ),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=weights.transforms().mean,
        std=weights.transforms().std
    ),
])

# ==================================================
# DATASETS
# ==================================================

train_dataset = datasets.ImageFolder(
    ROOT / "train",
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    ROOT / "val",
    transform=eval_transform
)

test_dataset = datasets.ImageFolder(
    ROOT / "test",
    transform=eval_transform
)

class_names = train_dataset.classes
num_classes = len(class_names)

assert val_dataset.class_to_idx == train_dataset.class_to_idx
assert test_dataset.class_to_idx == train_dataset.class_to_idx

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Classes:", class_names)
print("Train:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Test:", len(test_dataset))
print("Device:", DEVICE)

# ==================================================
# RESNET18 FINE-TUNING
# ==================================================

model = models.resnet18(weights=weights)

# Freeze all pretrained parameters first
for param in model.parameters():
    param.requires_grad = False

# Unfreeze the last residual block
for param in model.layer4.parameters():
    param.requires_grad = True

# Replace and train the classifier
model.fc = nn.Linear(
    model.fc.in_features,
    num_classes
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam([
    {
        "params": model.layer4.parameters(),
        "lr": BACKBONE_LR
    },
    {
        "params": model.fc.parameters(),
        "lr": CLASSIFIER_LR
    }
])

# Keep frozen BatchNorm layers in evaluation mode.
def configure_training_mode(model):
    model.train()

    model.conv1.eval()
    model.bn1.eval()
    model.layer1.eval()
    model.layer2.eval()
    model.layer3.eval()

    model.layer4.train()
    model.fc.train()

# ==================================================
# TRAINING
# ==================================================

best_f1 = -1.0
best_state = None
history = []

total_start = time.time()

for epoch in range(EPOCHS):
    epoch_start = time.time()

    configure_training_mode(model)

    running_loss = 0.0
    correct = 0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        correct += (
            outputs.argmax(dim=1) == labels
        ).sum().item()

    train_loss = running_loss / len(train_dataset)
    train_accuracy = correct / len(train_dataset)

    # Validation
    model.eval()

    val_loss = 0.0
    val_true = []
    val_pred = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            val_true.extend(labels.cpu().numpy())
            val_pred.extend(predictions.cpu().numpy())

    val_loss /= len(val_dataset)

    val_accuracy = accuracy_score(val_true, val_pred)

    _, _, val_f1, _ = precision_recall_fscore_support(
        val_true,
        val_pred,
        average="macro",
        zero_division=0
    )

    epoch_time = time.time() - epoch_start

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "val_macro_f1": val_f1,
        "epoch_time_seconds": epoch_time
    })

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_accuracy:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_accuracy:.4f} | "
        f"Val F1: {val_f1:.4f} | "
        f"Time: {epoch_time:.1f}s",
        flush=True
    )

    if val_f1 > best_f1:
        best_f1 = val_f1
        best_state = copy.deepcopy(model.state_dict())

# ==================================================
# SAVE BEST CHECKPOINT
# ==================================================

if best_state is None:
    raise RuntimeError("No valid checkpoint was produced.")

model.load_state_dict(best_state)

torch.save({
    "model_state_dict": model.state_dict(),
    "class_names": class_names,
    "class_to_idx": train_dataset.class_to_idx,
    "architecture": "ResNet18-FineTuned",
    "image_size": IMAGE_SIZE,
    "best_validation_macro_f1": best_f1,
    "backbone_lr": BACKBONE_LR,
    "classifier_lr": CLASSIFIER_LR,
}, OUTPUT / "best_model.pth")

pd.DataFrame(history).to_csv(
    OUTPUT / "training_history.csv",
    index=False
)

# ==================================================
# FINAL TEST EVALUATION
# ==================================================

model.eval()

test_true = []
test_pred = []

inference_start = time.time()

with torch.no_grad():
    for images, labels in test_loader:
        outputs = model(images.to(DEVICE))
        predictions = outputs.argmax(dim=1)

        test_true.extend(labels.numpy())
        test_pred.extend(predictions.cpu().numpy())

inference_time = time.time() - inference_start
total_training_time = time.time() - total_start - inference_time

accuracy = accuracy_score(test_true, test_pred)

precision, recall, f1, _ = precision_recall_fscore_support(
    test_true,
    test_pred,
    average="macro",
    zero_division=0
)

report = classification_report(
    test_true,
    test_pred,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

matrix = confusion_matrix(test_true, test_pred)

results = {
    "architecture": "ResNet18-FineTuned",
    "pretrained": True,
    "trainable_layers": ["layer4", "fc"],
    "device": str(DEVICE),
    "epochs": EPOCHS,
    "backbone_learning_rate": BACKBONE_LR,
    "classifier_learning_rate": CLASSIFIER_LR,
    "best_validation_macro_f1": best_f1,
    "test_accuracy": accuracy,
    "test_precision_macro": precision,
    "test_recall_macro": recall,
    "test_f1_macro": f1,
    "test_inference_time_seconds": inference_time,
    "training_time_seconds": total_training_time,
    "test_images": len(test_dataset),
    "class_names": class_names,
    "classification_report": report,
    "confusion_matrix": matrix.tolist()
}

with (OUTPUT / "evaluation.json").open("w") as f:
    json.dump(results, f, indent=4)

print("\n===== FINAL TEST RESULTS =====")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"Training time: {total_training_time:.2f}s")
print(f"Inference time: {inference_time:.2f}s")

print("\nClassification report:")
print(classification_report(
    test_true,
    test_pred,
    target_names=class_names,
    zero_division=0
))

print("\nConfusion matrix:")
print(matrix)

print("\nResults saved in:", OUTPUT)
