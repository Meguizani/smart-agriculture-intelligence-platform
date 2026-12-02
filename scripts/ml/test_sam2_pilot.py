from pathlib import Path
import csv
import time
import numpy as np
import torch

from PIL import Image, ImageDraw
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

ROOT = Path(__file__).resolve().parents[2]

REPO = ROOT / "third_party" / "sam2"
CHECKPOINT = REPO / "checkpoints" / "sam2.1_hiera_tiny.pt"
CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"

SAMPLE_CSV = (
    ROOT / "reports/ai_crop_intelligence/background_ablation/"
    "segmentation_sample_report.csv"
)

OUT = ROOT / "reports/ai_crop_intelligence/background_ablation/sam2_pilot"
OUT.mkdir(parents=True, exist_ok=True)

# Load the exact first Common Rust sample used in previous experiments.
with open(SAMPLE_CSV, newline="", encoding="utf-8") as f:
    samples = list(csv.DictReader(f))

sample = next(
    row for row in samples
    if row["image_id"] == "Common_Rust_01"
)

image_path = ROOT / sample["source_image"]
image = Image.open(image_path).convert("RGB")
image_np = np.array(image)

print("Image:", image_path)
print("Image dimensions:", image.size)
print("Device: CPU")
print("Loading SAM 2.1 Tiny...")

torch.set_num_threads(4)

start_load = time.time()

model = build_sam2(
    CONFIG,
    str(CHECKPOINT),
    device="cpu",
    apply_postprocessing=False,
)

predictor = SAM2ImagePredictor(model)

print(f"Model loaded in {time.time() - start_load:.1f}s")

# One foreground point and four background points.
points = np.array([
    [128, 128],
    [145, 65],
    [155, 190],
    [5, 5],
    [250, 5],
    [5, 250],
], dtype=np.float32)

labels = np.array([1, 1, 1, 0, 0, 0], dtype=np.int32)

print("Computing image embedding and masks...")
start_inference = time.time()

with torch.inference_mode():
    predictor.set_image(image_np)

    masks, scores, _ = predictor.predict(
        point_coords=points,
        point_labels=labels,
        multimask_output=True,
        normalize_coords=True,
    )

elapsed = time.time() - start_inference
print(f"Inference time: {elapsed:.1f}s")

# Save all candidates; do not assume the highest score is correct.
for i, mask in enumerate(masks):
    mask_img = Image.fromarray(
        (mask.astype(np.uint8) * 255)
    )

    mask_path = OUT / f"candidate_{i + 1}_mask.png"
    mask_img.save(mask_path)

    ratio = float(mask.mean())

    print(
        f"Candidate {i + 1}: "
        f"predicted IoU={float(scores[i]):.4f}, "
        f"foreground={ratio:.1%}, "
        f"mask={mask_path}"
    )

# Contact sheet with original, masks and overlays.
thumb_size = (256, 256)
panel = Image.new("RGB", (256 * 4, 320), "white")

original_thumb = image.resize(thumb_size)
panel.paste(original_thumb, (0, 40))

draw = ImageDraw.Draw(panel)
draw.text((5, 10), "Original", fill="black")

for i, mask in enumerate(masks):
    mask_img = Image.fromarray(
        (mask.astype(np.uint8) * 255)
    ).resize(thumb_size)

    x = 256 * (i + 1)
    panel.paste(mask_img.convert("RGB"), (x, 40))

    draw.text(
        (x + 5, 10),
        f"Candidate {i + 1} | IoU {float(scores[i]):.3f}",
        fill="black",
    )

    overlay = image.copy().convert("RGBA")
    color = Image.new("RGBA", image.size, (0, 255, 0, 100))
    alpha = Image.fromarray(
        (mask.astype(np.uint8) * 100)
    )
    color.putalpha(alpha)
    overlay = Image.alpha_composite(overlay, color).convert("RGB")

    overlay.save(OUT / f"candidate_{i + 1}_overlay.jpg")

contact_path = OUT / "sam2_pilot_contact_sheet.jpg"
panel.save(contact_path, quality=95)

# Save prompt coordinates for reproducibility.
with open(OUT / "prompts.txt", "w") as f:
    f.write(f"Image: {image_path}\n")
    f.write(f"Points: {points.tolist()}\n")
    f.write(f"Labels: {labels.tolist()}\n")
    f.write(f"Inference seconds: {elapsed:.2f}\n")

print("\nPilot completed.")
print("Contact sheet:", contact_path)
print("Output directory:", OUT)
