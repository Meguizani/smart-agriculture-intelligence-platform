from pathlib import Path
import csv

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights
from torch.utils.data import DataLoader

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_DIR = Path("data/processed/maize_disease/grouped_v1/test")
CHECKPOINT = Path(
    "results/maize_disease/resnet18_finetune/best_model.pth"
)
OUTPUT = Path("reports/ai_crop_intelligence/gradcam_finetuned")

OUTPUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
IMAGE_SIZE = 224
MAX_PER_CATEGORY = 3

torch.set_num_threads(8)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=True
)

class_names = checkpoint["class_names"]
weights = ResNet18_Weights.DEFAULT

model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(class_names))
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

print("Model loaded:", checkpoint["architecture"])
print("Classes:", class_names)

# --------------------------------------------------
# DATASET
# --------------------------------------------------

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

assert dataset.classes == class_names, (
    f"Class mismatch: {dataset.classes} vs {class_names}"
)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

# --------------------------------------------------
# PREDICT TEST SET
# --------------------------------------------------

all_predictions = []
all_confidences = []

with torch.no_grad():
    for images, labels in loader:
        outputs = model(images.to(DEVICE))
        probabilities = F.softmax(outputs, dim=1)

        confidence, predictions = probabilities.max(dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_confidences.extend(confidence.cpu().tolist())

# --------------------------------------------------
# SELECT EXAMPLES
# --------------------------------------------------

gray_idx = class_names.index("Gray_Leaf_Spot")
nlb_idx = class_names.index("Northern_Leaf_Blight")
healthy_idx = class_names.index("Healthy")

categories = {
    "gray_correct": (gray_idx, gray_idx),
    "gray_misclassified_as_nlb": (gray_idx, nlb_idx),
    "healthy_correct": (healthy_idx, healthy_idx),
}

selected = {}

for category, (true_idx, predicted_idx) in categories.items():
    candidates = [
        i for i, (_, label) in enumerate(dataset.samples)
        if label == true_idx
        and all_predictions[i] == predicted_idx
    ]

    selected[category] = candidates[:MAX_PER_CATEGORY]

    print(f"{category}: {len(selected[category])} images selected")

# --------------------------------------------------
# GRAD-CAM
# Target layer: final convolutional block of layer4
# --------------------------------------------------

activations = {}
gradients = {}

def forward_hook(module, inputs, output):
    activations["value"] = output

    output.register_hook(
        lambda grad: gradients.update({"value": grad})
    )

target_layer = model.layer4[-1].conv2

hook_handle = target_layer.register_forward_hook(forward_hook)

mean = np.array(weights.transforms().mean)
std = np.array(weights.transforms().std)

manifest = []

def generate_gradcam(index, category):
    image_tensor, true_label = dataset[index]

    model.zero_grad(set_to_none=True)
    activations.clear()
    gradients.clear()

    input_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    logits = model(input_tensor)
    probabilities = F.softmax(logits, dim=1)

    predicted_label = logits.argmax(dim=1).item()
    confidence = probabilities[0, predicted_label].item()

    # Explain the predicted class
    score = logits[0, predicted_label]
    score.backward()

    feature_maps = activations["value"]
    grads = gradients["value"]

    weights_cam = grads.mean(dim=(2, 3), keepdim=True)

    cam = (weights_cam * feature_maps).sum(dim=1)
    cam = F.relu(cam)

    cam = F.interpolate(
        cam.unsqueeze(1),
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False
    )[0, 0]

    cam = cam.detach().cpu().numpy()

    if cam.max() > cam.min():
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    else:
        cam = np.zeros_like(cam)

    # Recover original RGB image
    image = image_tensor.permute(1, 2, 0).numpy()
    image = np.clip(image * std + mean, 0, 1)

    # Display original and heatmap overlay
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(image)
    axes[1].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
    axes[1].set_title("Grad-CAM Overlay")
    axes[1].axis("off")

    true_name = class_names[true_label]
    predicted_name = class_names[predicted_label]

    fig.suptitle(
        f"Actual: {true_name} | "
        f"Predicted: {predicted_name} | "
        f"Confidence: {confidence:.3f}"
    )

    fig.tight_layout()

    filename = f"{category}_{index:04d}.png"

    fig.savefig(
        OUTPUT / filename,
        dpi=250,
        bbox_inches="tight"
    )
    plt.close(fig)

    manifest.append({
        "filename": filename,
        "category": category,
        "actual_class": true_name,
        "predicted_class": predicted_name,
        "confidence": confidence,
        "source_image": dataset.samples[index][0],
    })

    print(
        f"Generated: {filename} | "
        f"Actual: {true_name} | "
        f"Predicted: {predicted_name} | "
        f"Confidence: {confidence:.3f}"
    )

# --------------------------------------------------
# GENERATE SELECTED VISUALIZATIONS
# --------------------------------------------------

try:
    for category, indices in selected.items():
        for index in indices:
            generate_gradcam(index, category)
finally:
    hook_handle.remove()

# --------------------------------------------------
# SAVE MANIFEST
# --------------------------------------------------

manifest_path = OUTPUT / "gradcam_manifest.csv"

with manifest_path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "filename",
            "category",
            "actual_class",
            "predicted_class",
            "confidence",
            "source_image",
        ]
    )
    writer.writeheader()
    writer.writerows(manifest)

print("\n===== GRAD-CAM COMPLETED =====")
print("Images generated:", len(manifest))
print("Output directory:", OUTPUT)
print("Manifest:", manifest_path)
