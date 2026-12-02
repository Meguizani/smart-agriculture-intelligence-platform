from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image
from scipy import ndimage


ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    ROOT / "reports/ai_crop_intelligence/"
    "background_ablation/automatic_cleaning/candidate_masks"
)

OUTPUT_DIR = (
    ROOT / "reports/ai_crop_intelligence/"
    "background_ablation/automatic_cleaning/lcc_masks"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STRUCTURE = np.ones((3, 3), dtype=np.uint8)

records = []

for path in sorted(INPUT_DIR.glob("*_cleaned_candidate.png")):

    mask = np.array(
        Image.open(path).convert("L")
    ) > 127

    labels, count = ndimage.label(
        mask,
        structure=STRUCTURE
    )

    sizes = np.bincount(labels.ravel())

    if count == 0:
        raise ValueError(f"No foreground component: {path.name}")

    largest_id = 1 + np.argmax(sizes[1:])

    lcc = labels == largest_id

    removed_pixels = int(np.sum(mask & ~lcc))

    output_path = (
        OUTPUT_DIR /
        path.name.replace(
            "_cleaned_candidate",
            "_lcc_candidate"
        )
    )

    Image.fromarray(
        lcc.astype(np.uint8) * 255
    ).save(output_path)

    records.append({
        "image_id": path.stem,
        "input_foreground_pixels": int(mask.sum()),
        "lcc_foreground_pixels": int(lcc.sum()),
        "removed_pixels": removed_pixels,
        "removed_percentage": (
            removed_pixels / mask.sum() * 100
        ),
        "components_before": count,
        "output_mask": str(output_path.relative_to(ROOT))
    })

df = pd.DataFrame(records)

csv_path = OUTPUT_DIR / "lcc_comparison.csv"
df.to_csv(csv_path, index=False)

print("\nLCC RESULTS")
print(df.to_string(index=False))

print(f"\nSaved masks: {OUTPUT_DIR}")
print(f"Saved metrics: {csv_path}")
