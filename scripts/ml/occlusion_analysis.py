from pathlib import Path
import csv
import json
import random

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights

# ==================================================
# CONFIGURATION
# ==================================================

DATA_DIR = Path("data/processed/maize_disease/grouped_v1/test")
CHECKPOINT = Path(
    "results/maize_disease/resnet18_finetune/best_model.pth"
)
OUTPUT = Path("reports/ai_crop_intelligence/occlusion_analysis")

OUTPUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
IMAGE_SIZE = 224

GRID_SIZE = 4
PATCH_SIZE = IMAGE_SIZE // GRID_SIZE

MAX_CORRECT_PER_CLASS = 12
MAX_INCORRECT_PER_CLASS = 8

BATCH_SIZE = 32
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(8)

# ==================================================
# LOAD MODEL
# ==================================================

if not CHECKPOINT.exists():
    raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

class_names = checkpoint["class_names"]

model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(
    model.fc.in_features,
    len(class_names)
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

print("Model:", checkpoint["architecture"])
print("Classes:", class_names)

# ==================================================
# LOAD TEST DATA
# ==================================================

weights = ResNet18_Weights.DEFAULT

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=weights.transforms().mean,
        std=weights.transforms().std
    )
])

dataset = datasets.ImageFolder(
    DATA_DIR,
    transform=transform
)

assert dataset.classes == class_names

# ==================================================
# GET ORIGINAL PREDICTIONS
# ==================================================

original_predictions = []
original_confidences = []

with torch.no_grad():
    for start in range(0, len(dataset), BATCH_SIZE):
        images = torch.stack([
            dataset[i][0]
            for i in range(start, min(start + BATCH_SIZE, len(dataset)))
        ])

        outputs = model(images.to(DEVICE))
        probabilities = F.softmax(outputs, dim=1)

        confidence, predictions = probabilities.max(dim=1)

        original_predictions.extend(predictions.cpu().tolist())
        original_confidences.extend(confidence.cpu().tolist())

# ==================================================
# SELECT A BALANCED SAMPLE
# ==================================================

selected_indices = []

for class_idx, class_name in enumerate(class_names):
    correct = [
        i for i, (_, label) in enumerate(dataset.samples)
        if label == class_idx
        and original_predictions[i] == class_idx
    ]

    incorrect = [
        i for i, (_, label) in enumerate(dataset.samples)
        if label == class_idx
        and original_predictions[i] != class_idx
    ]

    random.shuffle(correct)
    random.shuffle(incorrect)

    chosen_correct = correct[:MAX_CORRECT_PER_CLASS]
    chosen_incorrect = incorrect[:MAX_INCORRECT_PER_CLASS]

    selected = chosen_correct + chosen_incorrect

    # Fill remaining places if a class has fewer errors
    remaining = MAX_CORRECT_PER_CLASS + MAX_INCORRECT_PER_CLASS - len(selected)

    unused = [
        i for i in correct[MAX_CORRECT_PER_CLASS:]
    ]

    random.shuffle(unused)
    selected.extend(unused[:remaining])

    selected_indices.extend(selected)

    print(
        f"{class_name}: "
        f"{len(chosen_correct)} correct + "
        f"{len(chosen_incorrect)} incorrect selected"
    )

selected_indices = sorted(set(selected_indices))

print("\nTotal selected images:", len(selected_indices))

# ==================================================
# OCCLUSION ANALYSIS
# ==================================================

# In normalized ImageNet space, zero represents
# the ImageNet mean color.
occlusion_value = 0.0

class_maps = {
    name: [] for name in class_names
}

all_maps = []

image_rows = []
cell_rows = []

for position, index in enumerate(selected_indices, start=1):

    image, true_label = dataset[index]
    true_name = class_names[true_label]

    original_prediction = original_predictions[index]
    predicted_name = class_names[original_prediction]

    baseline_confidence = original_confidences[index]

    # Create 16 occluded versions
    variants = []

    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):

            modified = image.clone()

            y1 = row * PATCH_SIZE
            y2 = y1 + PATCH_SIZE
            x1 = col * PATCH_SIZE
            x2 = x1 + PATCH_SIZE

            modified[:, y1:y2, x1:x2] = occlusion_value

            variants.append(modified)

    variants = torch.stack(variants)

    # Predict in batches
    occluded_probabilities = []

    with torch.no_grad():
        for start in range(0, len(variants), BATCH_SIZE):
            batch = variants[start:start + BATCH_SIZE]

            outputs = model(batch.to(DEVICE))
            probabilities = F.softmax(outputs, dim=1)

            # Track the original predicted class
            occluded_probabilities.extend(
                probabilities[:, original_prediction].cpu().tolist()
            )

    sensitivity_map = np.zeros((GRID_SIZE, GRID_SIZE))

    for cell_index, probability in enumerate(occluded_probabilities):

        row = cell_index // GRID_SIZE
        col = cell_index % GRID_SIZE

        # Positive value = confidence drop after occlusion
        drop = baseline_confidence - probability

        sensitivity_map[row, col] = drop

        cell_rows.append({
            "image_index": index,
            "source_image": dataset.samples[index][0],
            "true_class": true_name,
            "predicted_class": predicted_name,
            "baseline_confidence": baseline_confidence,
            "grid_row": row,
            "grid_column": col,
            "occluded_probability": probability,
            "confidence_drop": drop
        })

    class_maps[true_name].append(sensitivity_map)
    all_maps.append(sensitivity_map)

    image_rows.append({
        "image_index": index,
        "source_image": dataset.samples[index][0],
        "true_class": true_name,
        "predicted_class": predicted_name,
        "correct": true_label == original_prediction,
        "baseline_confidence": baseline_confidence,
        "max_confidence_drop": float(sensitivity_map.max()),
        "mean_confidence_drop": float(sensitivity_map.mean()),
        "most_sensitive_row": int(
            np.unravel_index(
                np.argmax(sensitivity_map),
                sensitivity_map.shape
            )[0]
        ),
        "most_sensitive_column": int(
            np.unravel_index(
                np.argmax(sensitivity_map),
                sensitivity_map.shape
            )[1]
        )
    })

    print(
        f"[{position}/{len(selected_indices)}] "
        f"{true_name} -> {predicted_name} | "
        f"Confidence: {baseline_confidence:.3f} | "
        f"Max drop: {sensitivity_map.max():.3f}",
        flush=True
    )

# ==================================================
# SAVE CSV FILES
# ==================================================

def save_csv(path, rows):
    if not rows:
        return

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

save_csv(OUTPUT / "image_sensitivity_summary.csv", image_rows)
save_csv(OUTPUT / "occlusion_cell_results.csv", cell_rows)

# ==================================================
# GENERATE HEATMAPS
# ==================================================

def save_heatmap(matrix, title, filename):

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(
        matrix,
        cmap="hot",
        interpolation="nearest"
    )

    ax.set_xticks(range(GRID_SIZE))
    ax.set_yticks(range(GRID_SIZE))

    ax.set_xticklabels([
        f"Column {i + 1}" for i in range(GRID_SIZE)
    ])

    ax.set_yticklabels([
        f"Row {i + 1}" for i in range(GRID_SIZE)
    ])

    ax.set_title(title)
    ax.set_xlabel("Image region")
    ax.set_ylabel("Image region")

    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            ax.text(
                col,
                row,
                f"{matrix[row, col]:.3f}",
                ha="center",
                va="center",
                color="white",
                fontsize=9
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Mean confidence drop"
    )

    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=300)
    plt.close(fig)

# Overall map
overall_map = np.mean(all_maps, axis=0)

save_heatmap(
    overall_map,
    "Overall Occlusion Sensitivity",
    "overall_occlusion_heatmap.png"
)

# Per-class maps
class_summary = {}

for class_name, maps in class_maps.items():

    if not maps:
        continue

    mean_map = np.mean(maps, axis=0)

    safe_name = class_name.lower()

    save_heatmap(
        mean_map,
        f"Occlusion Sensitivity - {class_name}",
        f"occlusion_{safe_name}.png"
    )

    class_summary[class_name] = {
        "images_analyzed": len(maps),
        "mean_confidence_drop": float(mean_map.mean()),
        "maximum_mean_confidence_drop": float(mean_map.max()),
        "most_sensitive_row": int(
            np.unravel_index(
                np.argmax(mean_map),
                mean_map.shape
            )[0]
        ),
        "most_sensitive_column": int(
            np.unravel_index(
                np.argmax(mean_map),
                mean_map.shape
            )[1]
        )
    }

# ==================================================
# SAVE EXPERIMENT SUMMARY
# ==================================================

summary = {
    "experiment": "Occlusion Sensitivity Analysis",
    "model": "ResNet18-FineTuned",
    "test_images_total": len(dataset),
    "images_analyzed": len(selected_indices),
    "grid_size": f"{GRID_SIZE}x{GRID_SIZE}",
    "patch_size_pixels": PATCH_SIZE,
    "occlusion_value_normalized": occlusion_value,
    "selection_seed": SEED,
    "class_results": class_summary,
    "interpretation_note": (
        "Positive confidence drop indicates that occluding a region "
        "reduced the probability of the original predicted class. "
        "This is a perturbation-based sensitivity measure, not proof "
        "of causal feature importance or background bias."
    )
}

with (OUTPUT / "occlusion_summary.json").open("w") as f:
    json.dump(summary, f, indent=4)

print("\n===== OCCLUSION ANALYSIS COMPLETED =====")
print("Images analyzed:", len(selected_indices))
print("Output directory:", OUTPUT)
print("Generated files:")
for path in sorted(OUTPUT.iterdir()):
    print("-", path.name)
