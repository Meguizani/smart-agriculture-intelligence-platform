
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path

ROOT = Path.cwd()
BASE = ROOT / "reports/ai_crop_intelligence/background_ablation_100"
RUN = BASE / "sam2_auto_test_4_v2"

df = pd.read_csv(RUN / "candidates.csv")
manifest = pd.read_csv(BASE / "sample_100_manifest.csv")

image_paths = dict(zip(manifest.image_id, manifest.image_path))

classes = [
    "Common_Rust",
    "Gray_Leaf_Spot",
    "Healthy",
    "Northern_Leaf_Blight",
]

panels = []
W, H = 256, 290

for class_name in classes:
    group = df[df["class"] == class_name]
    group = group.sort_values("area_ratio", ascending=False).head(3)

    if group.empty:
        continue

    image_id = group.iloc[0]["image_id"]
    original = Image.open(
        ROOT / image_paths[image_id]
    ).convert("RGB").resize((W, W))

    row = Image.new("RGB", (W * 4, H), "white")
    row.paste(original, (0, 30))

    ImageDraw.Draw(row).text(
        (5, 5), f"{class_name} - Original", fill="black"
    )

    for position, (_, item) in enumerate(group.iterrows(), start=1):
        mask = np.array(
            Image.open(ROOT / item["mask_path"]).convert("L")
        ) > 0

        image = np.array(original).copy()
        mask = np.array(
            Image.fromarray(mask.astype("uint8") * 255).resize((W, W))
        ) > 0

        image[mask] = (
            0.55 * image[mask] +
            0.45 * np.array([0, 255, 0])
        ).astype("uint8")

        row.paste(Image.fromarray(image), (position * W, 30))

        label = (
            f"Candidate {int(item['candidate'])} | "
            f"Area {item['area_ratio']:.1%}"
        )
        ImageDraw.Draw(row).text(
            (position * W + 5, 5), label, fill="black"
        )

    panels.append(row)

sheet = Image.new("RGB", (W * 4, H * len(panels)), "white")

for i, panel in enumerate(panels):
    sheet.paste(panel, (0, i * H))

output = RUN / "area_comparison.jpg"
sheet.save(output, quality=95)

print("Comparison saved:", output)
