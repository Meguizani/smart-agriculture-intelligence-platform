
from pathlib import Path
from collections import Counter, defaultdict
from sklearn.model_selection import StratifiedGroupKFold
import shutil
import json
import hashlib

RAW_DIR = Path("data/processed/maize_disease/raw")
OUTPUT_DIR = Path("data/processed/maize_disease/grouped_v1")

RANDOM_STATE = 42
EXTENSIONS = {".jpg", ".jpeg", ".png"}

CLASS_MAPPING = {
    "Corn___Cercospora_leaf_spot Gray_leaf_spot": "Gray_Leaf_Spot",
    "Corn___Common_rust": "Common_Rust",
    "Corn___healthy": "Healthy",
    "Corn___Northern_Leaf_Blight": "Northern_Leaf_Blight",
}

# Known near-duplicate pair:
# These images must remain in the same split.
DUPLICATE_PAIRS = [
    (
        ("Healthy", "image (250).jpg"),
        ("Healthy", "image (453).jpg"),
    ),
]


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    images = []
    labels = []
    groups = []

    for source_class, target_class in CLASS_MAPPING.items():
        class_dir = RAW_DIR / source_class

        if not class_dir.exists():
            raise FileNotFoundError(class_dir)

        for path in sorted(class_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                images.append(path)
                labels.append(target_class)
                groups.append(f"{target_class}:{path.name}")

    # Link the confirmed near-duplicate candidate
    group_map = {group: group for group in groups}

    for pair in DUPLICATE_PAIRS:
        first = f"{pair[0][0]}:{pair[0][1]}"
        second = f"{pair[1][0]}:{pair[1][1]}"

        if first not in group_map or second not in group_map:
            raise ValueError(f"Pair not found: {pair}")

        group_map[second] = first

    groups = [group_map[group] for group in groups]

    # Exact duplicate protection using SHA-256
    hash_to_group = {}

    for path, group in zip(images, groups):
        digest = sha256_file(path)

        if digest in hash_to_group:
            groups[groups.index(group)] = hash_to_group[digest]
        else:
            hash_to_group[digest] = group

    print("Total images:", len(images))
    print("Class distribution:", dict(Counter(labels)))
    print("Unique groups:", len(set(groups)))

    # Seven folds: 5 train, 1 validation, 1 test
    splitter = StratifiedGroupKFold(
        n_splits=7,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    folds = list(splitter.split(images, labels, groups))

    train_indices = []
    val_indices = []
    test_indices = []

    for fold_number, (train_idx, test_idx) in enumerate(folds):
        if fold_number == 0:
            test_indices = test_idx
        elif fold_number == 1:
            val_indices = test_idx
        else:
            train_indices.extend(test_idx)

    datasets = {
        "train": train_indices,
        "val": val_indices,
        "test": test_indices,
    }

    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            f"{OUTPUT_DIR} is not empty. Refusing to overwrite."
        )

    split_groups = {}

    for split, indices in datasets.items():
        split_groups[split] = {groups[i] for i in indices}

    # Explicit leakage verification
    assert split_groups["train"].isdisjoint(split_groups["val"])
    assert split_groups["train"].isdisjoint(split_groups["test"])
    assert split_groups["val"].isdisjoint(split_groups["test"])

    summary = {
        "total_images": len(images),
        "random_state": RANDOM_STATE,
        "method": "StratifiedGroupKFold",
        "n_splits": 7,
        "known_duplicate_pairs_grouped": 1,
        "splits": {},
    }

    for split, indices in datasets.items():
        counts = Counter(labels[i] for i in indices)

        summary["splits"][split] = {
            "total": len(indices),
            "groups": len(split_groups[split]),
            "classes": dict(counts),
        }

        for i in indices:
            source = images[i]
            destination = OUTPUT_DIR / split / labels[i]
            destination.mkdir(parents=True, exist_ok=True)

            shutil.copy2(source, destination / source.name)

    summary_path = OUTPUT_DIR / "dataset_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\nGrouped dataset created successfully!")

    for split, details in summary["splits"].items():
        print(split, details)

    print("\nGroup leakage check: PASSED")
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()

