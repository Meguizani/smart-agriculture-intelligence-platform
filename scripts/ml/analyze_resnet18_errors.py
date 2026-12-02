
from pathlib import Path
import csv
import torch
import torch.nn as nn
import pandas as pd
from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report

ROOT = Path("data/processed/maize_disease/grouped_v1")
MODEL_PATH = Path("results/maize_disease/resnet18_finetune/best_model.pth")
OUTPUT_DIR = Path("results/maize_disease/resnet18_finetune/error_analysis")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

test_dataset = datasets.ImageFolder(
    ROOT / "test",
    transform=transform
)

class_names = test_dataset.classes

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

# Accommodate checkpoints saved as either a state dict
# or a dictionary containing model_state_dict.
if "model_state_dict" in checkpoint:
    checkpoint = checkpoint["model_state_dict"]
elif "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]

model.load_state_dict(checkpoint)
model.to(DEVICE)
model.eval()

loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

rows = []
y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in loader:
        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)

        confidences, predictions = probabilities.max(dim=1)

        for i in range(len(labels)):
            image_path, true_label = test_dataset.samples[
                len(rows)
            ]

            predicted_label = predictions[i].item()

            row = {
                "image_path": image_path,
                "true_label": class_names[true_label],
                "predicted_label": class_names[predicted_label],
                "confidence": round(confidences[i].item(), 6),
                "correct": true_label == predicted_label
            }

            for j, class_name in enumerate(class_names):
                row[f"prob_{class_name}"] = round(
                    probabilities[i, j].item(), 6
                )

            rows.append(row)
            y_true.append(true_label)
            y_pred.append(predicted_label)

df = pd.DataFrame(rows)

predictions_file = OUTPUT_DIR / "test_predictions.csv"
errors_file = OUTPUT_DIR / "misclassified_images.csv"

df.to_csv(predictions_file, index=False)
df.loc[~df["correct"]].to_csv(errors_file, index=False)

print("\n=== TEST PREDICTIONS ===")
print("Images:", len(df))
print("Correct:", int(df["correct"].sum()))
print("Errors:", int((~df["correct"]).sum()))

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
))

print("\n=== CONFUSION MATRIX ===")
print(confusion_matrix(y_true, y_pred))

print("\nPredictions saved:", predictions_file)
print("Errors saved:", errors_file)
