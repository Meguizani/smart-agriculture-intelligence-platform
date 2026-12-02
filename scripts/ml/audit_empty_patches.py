import sys
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import Subset

sys.path.insert(0, "scripts/ml")

from datasets.mtc_density_dataset import MTCDensityDataset

dataset = MTCDensityDataset(split="val")

empty_indices = np.where(
    dataset.manifest["point_count"].to_numpy() == 0
)[0]

rng = np.random.default_rng(123)

selected = rng.choice(
    empty_indices,
    size=30,
    replace=False
)

fig, axes = plt.subplots(5, 6, figsize=(18, 15))

for ax, index in zip(axes.flat, selected):
    row = dataset.manifest.iloc[index]

    image = dataset._get_image(row["filename"])

    x0 = int(row["x0"])
    y0 = int(row["y0"])

    patch = image.crop((
        x0, y0,
        x0 + 512,
        y0 + 512
    ))

    ax.imshow(patch)
    ax.set_title(
        f"{row['filename']}\n{row['patch_id']}",
        fontsize=7
    )
    ax.axis("off")

plt.tight_layout()

output = Path("reports/mtc_sampling/empty_patches_audit.png")
output.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(output, dpi=160, bbox_inches="tight")
plt.close()

print("Empty validation patches:", len(empty_indices))
print("Saved:", output)
