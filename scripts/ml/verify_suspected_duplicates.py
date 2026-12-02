
from pathlib import Path
from PIL import Image
from skimage.metrics import structural_similarity
import imagehash
import numpy as np
import hashlib

ROOT = Path("data/processed/maize_disease/grouped_v1")

PAIRS = [
    (
        "val/Healthy/image (964).jpg",
        "test/Healthy/image (1113).jpg",
    ),
    (
        "val/Northern_Leaf_Blight/image (165).jpg",
        "test/Northern_Leaf_Blight/image (221).JPG",
    ),
    (
        "train/Northern_Leaf_Blight/image (481).jpg",
        "val/Northern_Leaf_Blight/image (525).JPG",
    ),
]

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def compare(path_a, path_b):
    with Image.open(path_a) as im:
        a = im.convert("RGB")
    with Image.open(path_b) as im:
        b = im.convert("RGB")

    hash_distance = imagehash.phash(a) - imagehash.phash(b)

    # Resize to common dimensions for structural comparison.
    size = (512, 512)
    a = a.resize(size)
    b = b.resize(size)

    arr_a = np.asarray(a)
    arr_b = np.asarray(b)

    ssim = structural_similarity(
        arr_a,
        arr_b,
        channel_axis=2,
        data_range=255
    )

    return hash_distance, ssim

for first, second in PAIRS:
    path_a = ROOT / first
    path_b = ROOT / second

    print("\n" + "=" * 65)
    print("IMAGE A:", first)
    print("IMAGE B:", second)

    print("Dimensions A:", Image.open(path_a).size)
    print("Dimensions B:", Image.open(path_b).size)

    print("SHA-256 identical:", sha256(path_a) == sha256(path_b))

    distance, ssim = compare(path_a, path_b)

    print("pHash distance:", distance)
    print(f"SSIM: {ssim:.4f}")
