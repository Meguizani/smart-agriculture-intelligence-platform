from pathlib import Path

ROOT = Path("data/processed/maize_disease")

PAIRS = [
    ("Healthy", "image (250).jpg", "image (453).jpg"),
    ("Northern_Leaf_Blight", "image (551).jpg", "image (681).JPG"),
    ("Healthy", "image (1113).jpg", "image (964).jpg"),
    ("Healthy", "image (372).jpg", "image (199).JPG"),
    ("Northern_Leaf_Blight", "image (948).jpg", "image (861).JPG"),
]

SPLITS = ["train", "val", "test"]


def find_image(split, class_name, filename):
    folder = ROOT / split / class_name

    if not folder.exists():
        return None

    for path in folder.iterdir():
        if path.is_file() and path.name.lower() == filename.lower():
            return path

    return None


print("\nDUPLICATE SPLIT LEAKAGE CHECK")
print("=" * 75)

for index, (class_name, first, second) in enumerate(PAIRS, 1):
    print(f"\nPAIR {index} - {class_name}")

    locations = []

    for filename in (first, second):
        found = []

        for split in SPLITS:
            result = find_image(split, class_name, filename)
            if result:
                found.append(split)

        print(f"  {filename}: {found if found else 'NOT FOUND'}")
        locations.append(found)

    if locations[0] and locations[1]:
        if set(locations[0]).isdisjoint(set(locations[1])):
            print("  WARNING: Images are in different splits")
        else:
            print("  Same split detected")
    else:
        print("  INCOMPLETE: At least one image was not found")

print("\nCheck completed.")
