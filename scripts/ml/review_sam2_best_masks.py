import csv
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

ROOT = Path.cwd()

RESULTS = ROOT / (
    "reports/ai_crop_intelligence/background_ablation/"
    "sam2_12_images/sam2_results.csv"
)

SAMPLES = ROOT / (
    "reports/ai_crop_intelligence/background_ablation/"
    "segmentation_sample_report.csv"
)

OUT = ROOT / (
    "reports/ai_crop_intelligence/background_ablation/"
    "sam2_12_images/review"
)

OUT.mkdir(parents=True, exist_ok=True)

with open(RESULTS, newline="", encoding="utf-8") as f:
    results = list(csv.DictReader(f))

with open(SAMPLES, newline="", encoding="utf-8") as f:
    samples = {
        row["image_id"]: row
        for row in csv.DictReader(f)
    }

# Select the highest predicted-IoU candidate for visual review only.
best = {}

for row in results:
    image_id = row["image_id"]

    if image_id not in best or float(row["predicted_iou"]) > float(
        best[image_id]["predicted_iou"]
    ):
        best[image_id] = row

selected_records = []
panels = []

for image_id, result in best.items():
    sample = samples[image_id]

    original = Image.open(
        ROOT / sample["source_image"]
    ).convert("RGB")

    mask = Image.open(
        ROOT / result["mask_path"]
    ).convert("L")

    original_np = np.asarray(original).astype(np.float32)
    mask_np = np.asarray(mask) >= 128

    # Green overlay for the selected foreground.
    overlay_np = original_np.copy()
    green = np.zeros_like(overlay_np)
    green[:, :, 1] = 255

    alpha = 0.40
    overlay_np[mask_np] = (
        (1 - alpha) * overlay_np[mask_np]
        + alpha * green[mask_np]
    )

    overlay = Image.fromarray(
        np.clip(overlay_np, 0, 255).astype(np.uint8)
    )

    ratio = float(mask_np.mean())
    score = float(result["predicted_iou"])

    panel = Image.new("RGB", (768, 300), "white")

    panel.paste(original.resize((256, 256)), (0, 35))
    panel.paste(
        mask.resize((256, 256)).convert("RGB"),
        (256, 35)
    )
    panel.paste(overlay.resize((256, 256)), (512, 35))

    draw = ImageDraw.Draw(panel)

    draw.text((5, 8), f"{image_id} - Original", fill="black")
    draw.text((261, 8), "Selected mask", fill="black")
    draw.text((517, 8), "Overlay", fill="black")

    panels.append(panel)

    selected_records.append({
        "image_id": image_id,
        "class": sample["class"],
        "selected_candidate": result["candidate"],
        "predicted_iou": score,
        "foreground_ratio": ratio,
        "mask_path": result["mask_path"],
    })

    mask.save(OUT / f"{image_id}_selected_mask.png")
    overlay.save(OUT / f"{image_id}_overlay.jpg")

# Contact sheet
columns = 2
rows = (len(panels) + columns - 1) // columns

sheet = Image.new(
    "RGB",
    (columns * 768, rows * 300),
    "white"
)

for i, panel in enumerate(panels):
    sheet.paste(
        panel,
        ((i % columns) * 768, (i // columns) * 300)
    )

sheet.save(OUT / "sam2_best_masks_review.jpg", quality=95)

with open(OUT / "selected_masks.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=selected_records[0].keys()
    )
    writer.writeheader()
    writer.writerows(selected_records)

print("Selected masks:", len(selected_records))
print("Review:", OUT / "sam2_best_masks_review.jpg")
print("CSV:", OUT / "selected_masks.csv")

for row in selected_records:
    print(
        f'{row["image_id"]}: '
        f'candidate={row["selected_candidate"]}, '
        f'IoU={row["predicted_iou"]:.3f}, '
        f'foreground={row["foreground_ratio"]:.1%}'
    )
