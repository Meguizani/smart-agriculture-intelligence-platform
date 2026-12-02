
from pathlib import Path
from PIL import Image
import imagehash
import matplotlib.pyplot as plt

ROOT = Path("data/processed/maize_disease/raw")
OUTPUT = Path("reports/data_analysis")
OUTPUT.mkdir(parents=True, exist_ok=True)

PAIRS = [
    (
        "Corn___healthy/image (250).jpg",
        "Corn___healthy/image (453).jpg",
    ),
    (
        "Corn___Northern_Leaf_Blight/image (551).jpg",
        "Corn___Northern_Leaf_Blight/image (681).JPG",
    ),
    (
        "Corn___healthy/image (1113).jpg",
        "Corn___healthy/image (964).jpg",
    ),
    (
        "Corn___healthy/image (372).jpg",
        "Corn___healthy/image (199).JPG",
    ),
    (
        "Corn___Northern_Leaf_Blight/image (948).jpg",
        "Corn___Northern_Leaf_Blight/image (861).JPG",
    ),
]

fig, axes = plt.subplots(
    len(PAIRS), 2, figsize=(10, 20)
)

for i, (first, second) in enumerate(PAIRS):
    path1 = ROOT / first
    path2 = ROOT / second

    with Image.open(path1) as img1:
        img1 = img1.convert("RGB")
        hash1 = imagehash.phash(img1)
        axes[i, 0].imshow(img1)

    with Image.open(path2) as img2:
        img2 = img2.convert("RGB")
        hash2 = imagehash.phash(img2)
        axes[i, 1].imshow(img2)

    distance = hash1 - hash2

    axes[i, 0].set_title(
        f"Image 1\n{path1.name}", fontsize=9
    )
    axes[i, 1].set_title(
        f"Image 2\n{path2.name}", fontsize=9
    )

    axes[i, 0].set_ylabel(
        f"Pair {i + 1}\nDistance: {distance}",
        fontsize=10,
    )

    axes[i, 0].axis("off")
    axes[i, 1].axis("off")

plt.suptitle(
    "Maize Disease Dataset - Near Duplicate Inspection",
    fontsize=14,
)
plt.tight_layout()

output_file = OUTPUT / "duplicate_inspection.png"
plt.savefig(output_file, dpi=150, bbox_inches="tight")
plt.close()

print(f"Inspection image saved: {output_file}")

