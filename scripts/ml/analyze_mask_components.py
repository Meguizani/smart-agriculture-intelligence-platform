from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]

FOLDER = (
    ROOT / "reports/ai_crop_intelligence/"
    "background_ablation/automatic_cleaning/candidate_masks"
)

STRUCTURE = np.ones((3, 3), dtype=np.uint8)

files = sorted(FOLDER.glob("*_cleaned_candidate.png"))

records = []

for path in files:
    mask = np.array(
        Image.open(path).convert("L")
    ) > 127

    labels, count = ndimage.label(
        mask,
        structure=STRUCTURE
    )

    sizes = np.bincount(labels.ravel())[1:]

    sizes = np.sort(sizes)[::-1]

    total = int(mask.sum())

    records.append({
        "image_id": path.stem.replace(
            "_cleaned_candidate", ""
        ),
        "foreground_components": count,
        "largest_component_pixels": (
            int(sizes[0]) if len(sizes) else 0
        ),
        "second_component_pixels": (
            int(sizes[1]) if len(sizes) > 1 else 0
        ),
        "largest_component_pct": (
            100 * sizes[0] / total if total else 0
        ),
        "components_under_25_pixels": int(
            np.sum(sizes < 25)
        ),
        "components_under_100_pixels": int(
            np.sum(sizes < 100)
        ),
    })

df = pd.DataFrame(records)

output = (
    ROOT / "reports/ai_crop_intelligence/"
    "background_ablation/automatic_cleaning/"
    "component_analysis.csv"
)

df.to_csv(output, index=False)

print(df.to_string(index=False))
print(f"\nSaved: {output}")
