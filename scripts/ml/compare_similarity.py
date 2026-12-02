
from pathlib import Path
from PIL import Image
import imagehash
import numpy as np
from skimage.metrics import structural_similarity

ROOT = Path("data/processed/maize_disease/raw")

PAIRS = [
    ("Corn___healthy/image (250).jpg",
     "Corn___healthy/image (453).jpg"),

    ("Corn___Northern_Leaf_Blight/image (551).jpg",
     "Corn___Northern_Leaf_Blight/image (681).JPG"),

    ("Corn___healthy/image (1113).jpg",
     "Corn___healthy/image (964).jpg"),

    ("Corn___healthy/image (372).jpg",
     "Corn___healthy/image (199).JPG"),

    ("Corn___Northern_Leaf_Blight/image (948).jpg",
     "Corn___Northern_Leaf_Blight/image (861).JPG"),
]


def load_image(path):
    with Image.open(path) as img:
        return img.convert("RGB")


print("=" * 65)
print("MAIZE DATASET - SIMILARITY ANALYSIS")
print("=" * 65)

for index, (first, second) in enumerate(PAIRS, start=1):
    img1 = load_image(ROOT / first)
    img2 = load_image(ROOT / second)

    hash1 = imagehash.phash(img1)
    hash2 = imagehash.phash(img2)
    phash_distance = hash1 - hash2

    array1 = np.array(img1)
    array2 = np.array(img2)

    ssim = structural_similarity(
        array1,
        array2,
        channel_axis=2,
        data_range=255
    )

    print(f"\nPAIR {index}")
    print(f"Image 1: {first}")
    print(f"Image 2: {second}")
    print(f"pHash distance: {phash_distance}")
    print(f"SSIM: {ssim:.4f}")

    if ssim >= 0.95:
        print("Result: Extremely similar - manual review required")
    elif ssim >= 0.85:
        print("Result: Highly similar - manual review required")
    elif ssim >= 0.70:
        print("Result: Moderately similar")
    else:
        print("Result: Low structural similarity")

print("\nAnalysis completed.")

