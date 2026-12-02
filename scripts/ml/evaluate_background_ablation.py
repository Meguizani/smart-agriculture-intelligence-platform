import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

ROOT = Path(".")
BASE = ROOT / "reports/ai_crop_intelligence/background_ablation"
DATA_DIR = BASE / "ablation_dataset"
CHECKPOINT = ROOT / "results/maize_disease/resnet18_finetune/best_model.pth"
OUTPUT = BASE / "evaluation"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(
        CHECKPOINT, map_location=DEVICE, weights_only=True
    )
    classes = checkpoint["class_names"]

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    manifest = pd.read_csv(DATA_DIR / "ablation_manifest.csv")
    results = []

    start = time.time()

    for _, row in manifest.iterrows():
        image_path = Path(row["image_path"])

        with Image.open(image_path) as img:
            tensor = TRANSFORM(img.convert("RGB")).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            probabilities = torch.softmax(model(tensor), dim=1)[0]

        predicted_idx = int(probabilities.argmax())
        true_class = row["class"]
        true_idx = classes.index(true_class)

        results.append({
            "image_id": row["image_id"],
            "class": true_class,
            "condition": row["condition"],
            "predicted_class": classes[predicted_idx],
            "confidence": float(probabilities[predicted_idx]),
            "true_class_probability": float(probabilities[true_idx]),
            "correct": classes[predicted_idx] == true_class,
            "image_path": str(image_path),
        })

    df = pd.DataFrame(results)
    df.to_csv(OUTPUT / "ablation_predictions.csv", index=False)

    summary = (
        df.groupby("condition")
        .agg(
            images=("correct", "count"),
            accuracy=("correct", "mean"),
            mean_confidence=("confidence", "mean"),
            mean_true_class_probability=("true_class_probability", "mean"),
        )
        .reset_index()
    )

    summary.to_csv(OUTPUT / "ablation_summary.csv", index=False)

    report = {
        "model": "ResNet18-FineTuned",
        "checkpoint": str(CHECKPOINT),
        "device": str(DEVICE),
        "classes": classes,
        "total_images": len(df),
        "elapsed_seconds": round(time.time() - start, 2),
        "summary": summary.to_dict(orient="records"),
    }

    with open(OUTPUT / "ablation_summary.json", "w") as f:
        json.dump(report, f, indent=4)

    print("\n=== BACKGROUND ABLATION RESULTS ===")
    print(summary.to_string(index=False))
    print(f"\nResults saved in: {OUTPUT}")
    print(f"Execution time: {report['elapsed_seconds']} seconds")


if __name__ == "__main__":
    main()
