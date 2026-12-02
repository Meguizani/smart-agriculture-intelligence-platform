from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

REPORT = Path("reports/data_analysis/extreme_pixel_analysis.csv")
OUTPUT = Path("reports/data_analysis/dark_images_inspection.png")

df = pd.read_csv(REPORT)

candidates = df.nlargest(20, "dark_pixel_pct")

fig, axes = plt.subplots(4, 5, figsize=(16, 13))
axes = axes.flatten()

for ax, (_, row) in zip(axes, candidates.iterrows()):
    path = Path(row["image"])

    with Image.open(path) as img:
        ax.imshow(img.convert("RGB"))

    ax.set_title(
        f"{path.name}\nDark pixels: {row['dark_pixel_pct']:.1f}%",
        fontsize=8
    )
    ax.axis("off")

fig.suptitle(
    "SAIP - Common Rust Dark Pixel Inspection",
    fontsize=14
)

plt.tight_layout()
plt.savefig(OUTPUT, dpi=160, bbox_inches="tight")
plt.close()

print(f"Inspection generated: {OUTPUT}")
print(f"Images inspected: {len(candidates)}")
