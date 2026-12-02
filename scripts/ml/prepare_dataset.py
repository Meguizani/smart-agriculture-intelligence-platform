
from pathlib import Path
from collections import Counter
from sklearn.model_selection import train_test_split
import shutil
import json

# Configuration
RAW_DIR = Path("data/processed/maize_disease/raw")
OUTPUT_DIR = Path("data/processed/maize_disease")
RANDOM_STATE = 42

SPLITS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

EXTENSIONS = {".jpg", ".jpeg", ".png"}

CLASS_MAPPING = {
    "Corn___Cercospora_leaf_spot Gray_leaf_spot": "Gray_Leaf_Spot",
    "Corn___Common_rust": "Common_Rust",
    "Corn___healthy": "Healthy",
    "Corn___Northern_Leaf_Blight": "Northern_Leaf_Blight",
}


def main():
    images = []
    labels = []

    for source_class, target_class in CLASS_MAPPING.items():
        class_dir = RAW_DIR / source_class

        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class: {class_dir}")

        class_images = [
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        ]

        images.extend(class_images)
        labels.extend([target_class] * len(class_images))

    print(f"Total images: {len(images)}")
    print("Class distribution:", dict(Counter(labels)))

    # Split: 70% train, 30% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        images,
        labels,
        test_size=0.30,
        stratify=labels,
        random_state=RANDOM_STATE,
    )

    # Split temporary: 50% validation, 50% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )

    datasets = {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }

    # Refuse to overwrite existing datasets
    for split in datasets:
        destination = OUTPUT_DIR / split
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError(
                f"{destination} is not empty. Refusing to overwrite."
            )

    summary = {
        "total_images": len(images),
        "random_state": RANDOM_STATE,
        "split_ratios": SPLITS,
        "classes": {},
        "splits": {},
    }

    for split, (split_images, split_labels) in datasets.items():
        counts = Counter(split_labels)
        summary["splits"][split] = {
            "total": len(split_images),
            "classes": dict(counts),
        }

        for image_path, label in zip(split_images, split_labels):
            target_dir = OUTPUT_DIR / split / label
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                image_path,
                target_dir / image_path.name,
            )

    for class_name in CLASS_MAPPING.values():
        summary["classes"][class_name] = sum(
            1 for label in labels if label == class_name
        )

    summary_path = OUTPUT_DIR / "dataset_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\nDataset preparation completed!")
    for split, details in summary["splits"].items():
        print(f"{split}: {details['total']} images")

    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()

