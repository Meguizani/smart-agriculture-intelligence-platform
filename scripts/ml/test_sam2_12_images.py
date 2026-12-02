
import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "third_party" / "sam2"

CHECKPOINT = REPO / "checkpoints" / "sam2.1_hiera_tiny.pt"
CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"

CSV_PATH = (
    ROOT
    / "reports/ai_crop_intelligence/background_ablation/"
    / "segmentation_sample_report.csv"
)

OUT = (
    ROOT
    / "reports/ai_crop_intelligence/background_ablation/"
    / "sam2_12_images"
)

OUT.mkdir(parents=True, exist_ok=True)

DEVICE = "cpu"
NUM_THREADS = 4

torch.set_num_threads(NUM_THREADS)


# ============================================================
# 2. DEFAULT PROMPTS
# ============================================================

# Three positive points for ordinary images.
DEFAULT_PROMPT = {
    "points": [
        [128, 128],
        [145, 65],
        [155, 190],
    ],
    "labels": [1, 1, 1],
}


# ============================================================
# 3. IMAGE-SPECIFIC PROMPTS
# ============================================================

PROMPTS = {

    # The leaf occupies almost the entire image.
    # Use positive points only.
    "Healthy_03": {
        "points": [
            [128, 128],
            [70, 50],
            [180, 200],
        ],
        "labels": [1, 1, 1],
    },

    # Northern Leaf Blight 02.
    # Positive points on the leaf.
    # Negative points on the gray background at left.
    "Northern_Leaf_Blight_02": {
        "points": [
            [100, 50],
            [170, 100],
            [190, 200],
            [70, 220],
            [10, 100],
            [10, 200],
        ],
        "labels": [1, 1, 1, 1, 0, 0],
    },

    # Northern Leaf Blight 03.
    # Positive points on the leaf.
    # Negative points on the gray background at right.
    "Northern_Leaf_Blight_03": {
        "points": [
            [80, 60],
            [120, 130],
            [160, 200],
            [190, 100],
            [240, 80],
            [240, 200],
        ],
        "labels": [1, 1, 1, 1, 0, 0],
    },
}


# ============================================================
# 4. CHECK FILES
# ============================================================

if not CHECKPOINT.exists():
    raise FileNotFoundError(
        f"SAM 2 checkpoint not found: {CHECKPOINT}"
    )

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Segmentation sample CSV not found: {CSV_PATH}"
    )

print("=" * 60)
print("SAM 2.1 TINY - 12 IMAGE SEGMENTATION EXPERIMENT")
print("=" * 60)

print("Project:", ROOT)
print("Repository:", REPO)
print("Checkpoint:", CHECKPOINT)
print("Device:", DEVICE)
print("CPU threads:", NUM_THREADS)


# ============================================================
# 5. LOAD SAM 2.1
# ============================================================

print("\nLoading SAM 2.1 Tiny...")

model_start = time.time()

model = build_sam2(
    CONFIG,
    str(CHECKPOINT),
    device=DEVICE,
    apply_postprocessing=False,
)

predictor = SAM2ImagePredictor(model)

model_load_time = time.time() - model_start

print(f"Model loaded in {model_load_time:.2f} seconds")


# ============================================================
# 6. LOAD IMAGE INVENTORY
# ============================================================

with open(
    CSV_PATH,
    "r",
    newline="",
    encoding="utf-8"
) as f:

    samples = list(csv.DictReader(f))

if not samples:
    raise RuntimeError("No images found in the sample CSV.")

print("\nNumber of images:", len(samples))


# ============================================================
# 7. SEGMENTATION
# ============================================================

records = []
panels = []

total_inference_time = 0.0

for index, sample in enumerate(samples, start=1):

    image_id = sample["image_id"]
    image_path = ROOT / sample["source_image"]
    image_class = sample["class"]

    if not image_path.exists():
        print(f"\nWARNING: Image not found: {image_path}")
        continue

    print("\n" + "-" * 60)
    print(f"[{index}/{len(samples)}] Processing: {image_id}")
    print("Class:", image_class)

    # Load original image.
    image = Image.open(image_path).convert("RGB")
    image_np = np.asarray(image)

    height, width = image_np.shape[:2]

    print(f"Image dimensions: {width} x {height}")

    # Retrieve image-specific prompt or default prompt.
    prompt = PROMPTS.get(
        image_id,
        DEFAULT_PROMPT
    )

    point_coords = np.asarray(
        prompt["points"],
        dtype=np.float32
    )

    point_labels = np.asarray(
        prompt["labels"],
        dtype=np.int32
    )

    print("Positive points:", int(np.sum(point_labels == 1)))
    print("Negative points:", int(np.sum(point_labels == 0)))

    # --------------------------------------------------------
    # SAM 2 inference
    # --------------------------------------------------------

    inference_start = time.time()

    with torch.inference_mode():

        predictor.set_image(image_np)

        masks, scores, _ = predictor.predict(
            point_coords=point_coords,
            point_labels=point_labels,
            multimask_output=True,
            normalize_coords=True,
        )

    inference_time = time.time() - inference_start

    total_inference_time += inference_time

    print(f"Inference time: {inference_time:.2f}s")

    # --------------------------------------------------------
    # Save all three candidate masks
    # --------------------------------------------------------

    candidate_masks = []

    for candidate_index, (mask, score) in enumerate(
        zip(masks, scores),
        start=1
    ):

        mask = np.asarray(mask).astype(bool)

        foreground_ratio = float(mask.mean())
        predicted_iou = float(score)

        mask_path = (
            OUT
            / f"{image_id}_candidate_{candidate_index}.png"
        )

        mask_image = Image.fromarray(
            mask.astype(np.uint8) * 255
        )

        mask_image.save(mask_path)

        candidate_masks.append(mask_image)

        records.append({
            "image_id": image_id,
            "class": image_class,
            "candidate": candidate_index,
            "predicted_iou": predicted_iou,
            "foreground_ratio": foreground_ratio,
            "inference_seconds": inference_time,
            "mask_path": str(mask_path.relative_to(ROOT)),
        })

        print(
            f"Candidate {candidate_index}: "
            f"IoU={predicted_iou:.4f}, "
            f"foreground={foreground_ratio:.1%}"
        )

    # --------------------------------------------------------
    # Build visual comparison panel
    # --------------------------------------------------------

    panel_width = 1024
    panel_height = 284

    panel = Image.new(
        "RGB",
        (panel_width, panel_height),
        "white"
    )

    draw = ImageDraw.Draw(panel)

    display_size = (256, 256)

    # Original image.
    original_display = image.resize(display_size)

    panel.paste(
        original_display,
        (0, 28)
    )

    draw.text(
        (5, 5),
        f"{image_id} Original",
        fill="black"
    )

    # Three candidate masks.
    for candidate_index, mask_image in enumerate(
        candidate_masks,
        start=1
    ):

        x = 256 * candidate_index

        mask_display = mask_image.resize(display_size)

        panel.paste(
            mask_display.convert("RGB"),
            (x, 28)
        )

        candidate_score = float(scores[candidate_index - 1])

        draw.text(
            (x + 5, 5),
            f"Candidate {candidate_index} | "
            f"IoU {candidate_score:.3f}",
            fill="black"
        )

    panels.append(panel)


# ============================================================
# 8. SAVE RESULTS CSV
# ============================================================

if not records:
    raise RuntimeError("No segmentation results were generated.")

results_csv = OUT / "sam2_results.csv"

with open(
    results_csv,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=records[0].keys()
    )

    writer.writeheader()
    writer.writerows(records)


# ============================================================
# 9. GENERATE CONTACT SHEET
# ============================================================

columns = 2
rows = (len(panels) + columns - 1) // columns

sheet = Image.new(
    "RGB",
    (
        columns * 1024,
        rows * 284
    ),
    "white"
)

for i, panel in enumerate(panels):

    x = (i % columns) * 1024
    y = (i // columns) * 284

    sheet.paste(
        panel,
        (x, y)
    )

contact_sheet = OUT / "sam2_12_images_contact_sheet.jpg"

sheet.save(
    contact_sheet,
    quality=95
)


# ============================================================
# 10. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("SAM 2.1 SEGMENTATION COMPLETED")
print("=" * 60)

print("Images processed:", len(panels))
print("Candidate masks generated:", len(records))
print("Model loading time:", f"{model_load_time:.2f}s")
print("Total inference time:", f"{total_inference_time:.2f}s")

if panels:
    print(
        "Average inference time:",
        f"{total_inference_time / len(panels):.2f}s/image"
    )

print("\nGenerated files:")
print("Results CSV:", results_csv)
print("Contact sheet:", contact_sheet)
print("Output directory:", OUT)

print("\nIMPORTANT:")
print(
    "Predicted IoU is SAM 2's internal quality estimate. "
    "It is not ground-truth IoU."
)
print(
    "Candidate masks must be visually validated before "
    "using them in background ablation."
)

