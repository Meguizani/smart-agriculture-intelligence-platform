
import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator


ROOT = Path.cwd()

MANIFEST = ROOT / "reports/ai_crop_intelligence/background_ablation_100/sample_100_manifest.csv"
OUTPUT = ROOT / "reports/ai_crop_intelligence/background_ablation_100/sam2_auto_test_4_v2"

CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
CHECKPOINT = "third_party/sam2/checkpoints/sam2.1_hiera_tiny.pt"

CLASSES = [
    "Common_Rust",
    "Gray_Leaf_Spot",
    "Healthy",
    "Northern_Leaf_Blight",
]

OUTPUT.mkdir(parents=True, exist_ok=True)
(OUTPUT / "masks").mkdir(exist_ok=True)

torch.set_num_threads(4)

print("Loading SAM2.1 Tiny...")
model = build_sam2(CONFIG, CHECKPOINT, device="cpu")

generator = SAM2AutomaticMaskGenerator(
    model=model,
    points_per_side=32,
    points_per_batch=16,
    pred_iou_thresh=0.65,
    stability_score_thresh=0.85,
    min_mask_region_area=50,
    crop_n_layers=1,
    output_mode="binary_mask",
)

# Read manifest and select first image of each class.
with MANIFEST.open("r", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

selected = []
for class_name in CLASSES:
    matches = [r for r in rows if r["class"] == class_name]
    if not matches:
        raise RuntimeError(f"No image found for {class_name}")
    selected.append(matches[0])

results = []
contact_images = []

for row in selected:
    image_id = row["image_id"]
    class_name = row["class"]
    image_path = ROOT / row["image_path"]

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    print(f"\nProcessing: {image_id}")

    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)

    start = time.time()
    masks = generator.generate(image_np)
    elapsed = time.time() - start

    print(f"Candidates: {len(masks)} | Time: {elapsed:.2f}s")

    # Rank candidates by predicted IoU, without claiming
    # that the highest score is necessarily the whole leaf.
    masks = sorted(
        masks,
        key=lambda m: m.get("predicted_iou", 0),
        reverse=True,
    )

    panels = [image.copy()]
    draw_labels = ["Original"]

    for index, item in enumerate(masks):
        mask = item["segmentation"].astype(bool)
        area_ratio = float(mask.mean())

        mask_name = f"{image_id}_candidate_{index + 1:02d}.png"
        mask_path = OUTPUT / "masks" / mask_name

        Image.fromarray((mask * 255).astype(np.uint8)).save(mask_path)

        results.append({
            "image_id": image_id,
            "class": class_name,
            "candidate": index + 1,
            "area_pixels": int(item["area"]),
            "area_ratio": area_ratio,
            "predicted_iou": float(item.get("predicted_iou", 0)),
            "stability_score": float(item.get("stability_score", 0)),
            "bbox": str(item.get("bbox", [])),
            "mask_path": str(mask_path.relative_to(ROOT)),
            "inference_seconds": elapsed,
        })

        # Keep the first three candidates for visual comparison.
        if index < 3:
            overlay = np.array(image).copy()
            overlay[mask] = (
                0.55 * overlay[mask] + 0.45 * np.array([0, 255, 0])
            ).astype(np.uint8)

            panels.append(Image.fromarray(overlay))
            draw_labels.append(f"Mask {index + 1}")

    # Build a contact sheet for this image.
    panel_width, panel_height = 256, 286
    sheet = Image.new(
        "RGB",
        (panel_width * len(panels), panel_height),
        "white",
    )

    for i, panel in enumerate(panels):
        panel = panel.resize((256, 256))
        sheet.paste(panel, (i * panel_width, 25))
        ImageDraw.Draw(sheet).text(
            (i * panel_width + 5, 5),
            draw_labels[i],
            fill="black",
        )

    contact_images.append(sheet)

# Save candidate metadata.
csv_path = OUTPUT / "candidates.csv"
if results:
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

# Combine the four image comparisons.
final_sheet = Image.new(
    "RGB",
    (max(x.width for x in contact_images),
     sum(x.height for x in contact_images)),
    "white",
)

y = 0
for sheet in contact_images:
    final_sheet.paste(sheet, (0, y))
    y += sheet.height

final_sheet.save(OUTPUT / "contact_sheet.jpg", quality=95)

print("\n========== TEST COMPLETED ==========")
print("Images processed:", len(selected))
print("Total mask candidates:", len(results))
print("Metadata:", csv_path)
print("Contact sheet:", OUTPUT / "contact_sheet.jpg")
print("Masks directory:", OUTPUT / "masks")
