
from pathlib import Path
from PIL import Image
import imagehash
from itertools import combinations

ROOT = Path("data/processed/maize_disease/grouped_v1")
SPLITS = ["train", "val", "test"]
EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Maximum distance considered a candidate
THRESHOLD = 8

hashes = {}

print("=== PERCEPTUAL HASH AUDIT ===")

for split in SPLITS:
    hashes[split] = []

    for path in sorted((ROOT / split).rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue

        try:
            with Image.open(path) as image:
                phash = imagehash.phash(image.convert("RGB"))

            hashes[split].append((path, int(str(phash), 16)))

        except Exception as error:
            print(f"Could not process {path}: {error}")

    print(f"{split}: {len(hashes[split])} images")

print("\n=== CROSS-SPLIT COMPARISON ===")

pairs_found = 0

for split_a, split_b in combinations(SPLITS, 2):
    print(f"\nComparing {split_a} vs {split_b}...")

    for path_a, hash_a in hashes[split_a]:
        for path_b, hash_b in hashes[split_b]:
            distance = (hash_a ^ hash_b).bit_count()

            if distance <= THRESHOLD:
                pairs_found += 1

                if distance <= 4:
                    level = "VERY SIMILAR"
                else:
                    level = "POSSIBLE MATCH"

                print(f"\n[{level}] Distance: {distance}")
                print(f"  Image A: {path_a}")
                print(f"  Image B: {path_b}")

print("\n=== FINAL RESULTS ===")
print("Threshold:", THRESHOLD)
print("Potential cross-split matches:", pairs_found)

if pairs_found == 0:
    print("No perceptual matches found at this threshold.")
else:
    print("Manual visual inspection is required.")
