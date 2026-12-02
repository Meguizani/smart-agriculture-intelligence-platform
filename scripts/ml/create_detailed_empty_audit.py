from pathlib import Path
import math
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path.cwd()
IMAGE_DIR = ROOT / "data/external/mtc_uav/maize_tassels_counting_uav_dataset/images"
AUDIT_DIR = ROOT / "reports/mtc_sampling/audit_50"
OUTPUT_DIR = AUDIT_DIR / "detailed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sample = pd.read_csv(AUDIT_DIR / "sampled_patches.csv")

for batch in range(5):
    subset = sample.iloc[batch * 10:(batch + 1) * 10]

    fig, axes = plt.subplots(2, 5, figsize=(22, 10))
    axes = axes.flatten()

    for j, (_, row) in enumerate(subset.iterrows()):
        image = Image.open(IMAGE_DIR / row["filename"]).convert("RGB")

        x0 = int(row["x0"])
        y0 = int(row["y0"])

        patch = image.crop((x0, y0, x0 + 512, y0 + 512))

        axes[j].imshow(patch)
        axes[j].set_title(
            f"Patch #{batch * 10 + j + 1}\n{row['filename']}",
            fontsize=8
        )
        axes[j].axis("off")

    plt.suptitle(
        f"Inspection détaillée des patches vides — Groupe {batch + 1}/5",
        fontsize=15
    )
    plt.tight_layout()

    output = OUTPUT_DIR / f"audit_group_{batch + 1}.png"
    plt.savefig(output, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output}")
