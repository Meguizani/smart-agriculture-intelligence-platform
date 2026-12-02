from pathlib import Path
import sys
import time
import ast

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "third_party" / "sam2"
sys.path.insert(0, str(REPO))

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

BASE = ROOT / "reports/ai_crop_intelligence/background_ablation_100"
MANIFEST = BASE / "sample_100_manifest.csv"
PROMPTS = BASE / "prompt_preview/prompt_preview.csv"
OUT = BASE / "sam2_pilot_12"

CHECKPOINT = REPO / "checkpoints/sam2.1_hiera_tiny.pt"
CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"

DEVICE = "cpu"
torch.set_num_threads(4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    masks_dir = OUT / "candidate_masks"
    masks_dir.mkdir(exist_ok=True)

    images = pd.read_csv(MANIFEST)
    prompts = pd.read_csv(PROMPTS)

    selected = (
        images.groupby("class", sort=True)
        .head(3)
        .merge(prompts, on=["image_id", "class"], validate="one_to_one")
    )

    if len(selected) != 12:
        raise RuntimeError(f"Expected 12 images, found {len(selected)}")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    print("Loading SAM2.1 Tiny...")
    start = time.time()

    model = build_sam2(
        CONFIG,
        str(CHECKPOINT),
        device=DEVICE,
        apply_postprocessing=False,
    )
    predictor = SAM2ImagePredictor(model)

    print(f"Model loaded in {time.time() - start:.1f}s")

    records = []
    panels = []

    for index, row in selected.iterrows():
        image_id = row["image_id"]
        image_path = ROOT / row["image_path"]

        points = [
            ast.literal_eval(row["point_1"]),
            ast.literal_eval(row["point_2"]),
            ast.literal_eval(row["point_3"]),
        ]

        coords = np.asarray(points, dtype=np.float32)
        labels = np.ones(len(points), dtype=np.int32)

        with Image.open(image_path) as im:
            original = im.convert("RGB")
            image_np = np.array(original, copy=True)

        print(f"\n[{len(records)//3 + 1}/12] {image_id}")
        print("Points:", points)

        start = time.time()

        with torch.inference_mode():
            predictor.set_image(image_np)
            masks, scores, _ = predictor.predict(
                point_coords=coords,
                point_labels=labels,
                multimask_output=True,
                normalize_coords=True,
            )

        elapsed = time.time() - start
        candidate_images = []

        for candidate, (mask, score) in enumerate(
            zip(masks, scores), start=1
        ):
            mask = np.asarray(mask).squeeze().astype(bool)
            ratio = float(mask.mean())

            mask_path = masks_dir / (
                f"{image_id}_candidate_{candidate}.png"
            )
            Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)

            records.append({
                "image_id": image_id,
                "class": row["class"],
                "candidate": candidate,
                "predicted_iou": float(score),
                "foreground_ratio": ratio,
                "inference_seconds": elapsed,
                "mask_path": str(mask_path.relative_to(ROOT)),
            })

            # Red overlay on the original image
            overlay = np.array(original).copy()
            overlay[mask] = (
                0.55 * overlay[mask] + 0.45 * np.array([255, 0, 0])
            ).astype(np.uint8)

            candidate_images.append(Image.fromarray(overlay))

            print(
                f"  Candidate {candidate}: "
                f"score={float(score):.4f}, "
                f"foreground={ratio:.1%}"
            )

        # Panel: original + three candidate overlays
        tile_w, tile_h = 256, 290
        panel = Image.new("RGB", (tile_w * 4, tile_h), "white")
        draw = ImageDraw.Draw(panel)

        views = [original] + candidate_images
        labels_text = ["Original", "Candidate 1", "Candidate 2", "Candidate 3"]

        for j, (view, label) in enumerate(zip(views, labels_text)):
            view.thumbnail((250, 256))
            panel.paste(view, (j * tile_w + 3, 25))
            draw.text((j * tile_w + 5, 5), label, fill="black")

        panels.append((image_id, panel))

    pd.DataFrame(records).to_csv(
        OUT / "pilot_candidates.csv", index=False
    )

    # Contact sheet: 12 panels
    contact = Image.new("RGB", (1024, 290 * len(panels)), "white")
    draw = ImageDraw.Draw(contact)

    for i, (image_id, panel) in enumerate(panels):
        y = i * 290
        contact.paste(panel, (0, y))
        draw.text((5, y + 270), image_id, fill="blue")

    contact.save(OUT / "pilot_contact_sheet.jpg", quality=92)

    print("\n=== PILOT COMPLETE ===")
    print("Images:", len(selected))
    print("Candidate masks:", len(records))
    print("CSV:", OUT / "pilot_candidates.csv")
    print("Contact sheet:", OUT / "pilot_contact_sheet.jpg")


if __name__ == "__main__":
    main()
