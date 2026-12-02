from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

REPORT = Path("reports/data_analysis/image_quality_report.csv")
OUTPUT = Path("reports/data_analysis/low_sharpness_inspection.png")

df = pd.read_csv(REPORT)

candidates = df.nsmallest(20, "blur_score")

fig, axes = plt.subplots(4, 5, figsize=(16, 13))
axes = axes.flatten()

for ax, (_, row) in zip(axes, candidates.iterrows()):
    path = Path(row["image"])

    with Image.open(path) as img:
        ax.imshow(img.convert("RGB"))

    ax.set_title(
        f"{path.name}\nBlur: {row['blur_score']:.2f}",
        fontsize=8
    )
    ax.axis("off")

fig.suptitle(
    "SAIP - Inspection of 20 Lowest Sharpness Images",
    fontsize=14
)

plt.tight_layout()
plt.savefig(OUTPUT, dpi=160, bbox_inches="tight")
plt.close()

print(f"Inspection generated: {OUTPUT}")
print(f"Images displayed: {len(candidates)}")
