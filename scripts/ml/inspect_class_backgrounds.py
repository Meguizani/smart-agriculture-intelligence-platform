from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import random

ROOT = Path("data/processed/maize_disease/raw")
OUTPUT = Path("reports/data_analysis/class_background_comparison.png")

random.seed(42)

classes = sorted([
    p for p in ROOT.iterdir()
    if p.is_dir() and p.name.startswith("Corn___")
])

fig, axes = plt.subplots(4, 5, figsize=(15, 12))

for row, class_dir in enumerate(classes):
    images = [
        p for p in class_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    selected = random.sample(images, min(5, len(images)))

    for col, path in enumerate(selected):
        with Image.open(path) as img:
            axes[row, col].imshow(img.convert("RGB"))

        axes[row, col].set_title(path.name, fontsize=8)
        axes[row, col].axis("off")

    axes[row, 0].set_ylabel(
        class_dir.name.replace("Corn___", ""),
        fontsize=9
    )

fig.suptitle("SAIP - Background Comparison by Disease Class")
plt.tight_layout()
plt.savefig(OUTPUT, dpi=160, bbox_inches="tight")
plt.close()

print("Generated:", OUTPUT)
