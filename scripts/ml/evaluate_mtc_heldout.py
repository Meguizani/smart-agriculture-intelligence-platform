from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from scipy.stats import pearsonr, spearmanr

ROOT = Path.cwd()

sys.path.insert(0, str(ROOT / "scripts/ml"))
sys.path.insert(0, str(ROOT / "scripts/ml/models"))

from datasets.mtc_density_dataset import MTCDensityDataset
from mtc_density_only import MTCDensityOnlyCNN


DEVICE = torch.device("cpu")
BATCH_SIZE = 2
torch.set_num_threads(4)

TEST_MANIFEST = ROOT / "reports/mtc_uav_heldout_test_manifest.csv"

OUTPUT_DIR = ROOT / "reports/mtc_uav_heldout_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "baseline": ROOT / (
        "checkpoints/mtc_uav/density_consistency_lr1e4/"
        "density_consistency_lr1e4_best.pth"
    ),
    "empty_005": ROOT / (
        "checkpoints/mtc_uav/density_empty_005/"
        "density_empty_005_best.pth"
    ),
    "empty_010": ROOT / (
        "checkpoints/mtc_uav/density_empty_010/"
        "density_empty_010_best.pth"
    ),
}


def safe_correlation(target, prediction, method="pearson"):
    if len(target) < 2 or np.std(target) == 0 or np.std(prediction) == 0:
        return np.nan

    if method == "pearson":
        return float(pearsonr(target, prediction).statistic)

    return float(spearmanr(target, prediction).statistic)


def calculate_metrics(df, prediction_column):
    target = df["target"].to_numpy(dtype=float)
    prediction = df[prediction_column].to_numpy(dtype=float)

    errors = prediction - target

    return {
        "N": len(df),
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        "Bias": float(np.mean(errors)),
        "Prediction_mean": float(np.mean(prediction)),
        "Prediction_std": float(np.std(prediction)),
        "Pearson": safe_correlation(target, prediction, "pearson"),
        "Spearman": safe_correlation(target, prediction, "spearman"),
    }


def main():
    print("========== HELD-OUT TEST ==========")

    test_manifest = pd.read_csv(TEST_MANIFEST)

    print("Original images:", test_manifest["filename"].nunique())
    print("Test patches:", len(test_manifest))

    # Load the existing dataset implementation and replace only its manifest.
    # The original image loading and density generation remain unchanged.
    dataset = MTCDensityDataset(split="train")
    dataset.manifest = test_manifest.reset_index(drop=True)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    loaded_models = {}

    print("\n========== LOADING CHECKPOINTS ==========")

    for name, checkpoint_path in MODELS.items():
        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)

        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True,
        )

        model = MTCDensityOnlyCNN().to(DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        loaded_models[name] = model

        print(
            f"{name}: loaded | "
            f"best_step={checkpoint.get('best_step')} | "
            f"best_MAE={checkpoint.get('best_mae')} | "
            f"empty_weight={checkpoint.get('empty_weight', 0.0)}"
        )

    records = []
    print("\n========== RUNNING INFERENCE ==========")

    with torch.inference_mode():
        for batch_idx, (images, densities, counts) in enumerate(loader):
            images = images.to(DEVICE)

            batch_predictions = {}

            for name, model in loaded_models.items():
                predicted_density = model(images)

                predicted_counts = predicted_density.sum(
                    dim=(1, 2, 3)
                )

                batch_predictions[name] = (
                    predicted_counts.cpu().numpy()
                )

            start = batch_idx * BATCH_SIZE
            end = start + len(counts)

            batch_manifest = test_manifest.iloc[start:end]

            for i in range(len(counts)):
                row = batch_manifest.iloc[i]

                record = {
                    "filename": row["filename"],
                    "patch_id": row["patch_id"],
                    "x0": int(row["x0"]),
                    "y0": int(row["y0"]),
                    "target": float(counts[i]),
                    "manifest_point_count": int(row["point_count"]),
                }

                for name in MODELS:
                    record[f"prediction_{name}"] = float(
                        batch_predictions[name][i]
                    )

                records.append(record)

            if (batch_idx + 1) % 250 == 0:
                print(
                    f"Processed {min((batch_idx + 1) * BATCH_SIZE, len(dataset))}"
                    f"/{len(dataset)} patches"
                )

    results = pd.DataFrame(records)

    # Verify that the Dataset generated exactly the expected annotation counts.
    if not np.array_equal(
        results["target"].to_numpy(),
        results["manifest_point_count"].to_numpy(),
    ):
        raise ValueError(
            "Dataset targets do not match point_count in the test manifest."
        )

    prediction_path = OUTPUT_DIR / "heldout_predictions.csv"
    results.to_csv(prediction_path, index=False)

    print("\n========== GLOBAL METRICS ==========")

    global_rows = []

    for name in MODELS:
        prediction_column = f"prediction_{name}"
        metrics = calculate_metrics(results, prediction_column)
        metrics["model"] = name
        global_rows.append(metrics)

        print(f"\n{name}")
        for key, value in metrics.items():
            if key != "model":
                print(f"{key}: {value:.6f}")

    global_df = pd.DataFrame(global_rows)
    global_df.to_csv(OUTPUT_DIR / "heldout_summary.csv", index=False)

    print("\n========== DENSITY GROUP METRICS ==========")

    results["density_group"] = pd.cut(
        results["target"],
        bins=[-1, 0, 2, 5, 10, 20, float("inf")],
        labels=["0", "1-2", "3-5", "6-10", "11-20", "21+"],
    )

    group_rows = []

    for group in ["0", "1-2", "3-5", "6-10", "11-20", "21+"]:
        subset = results[results["density_group"] == group]

        for name in MODELS:
            metrics = calculate_metrics(
                subset,
                f"prediction_{name}",
            )
            metrics["density_group"] = group
            metrics["model"] = name
            group_rows.append(metrics)

            print(
                f"Group {group:>5} | {name:10} | "
                f"N={metrics['N']:4} | "
                f"MAE={metrics['MAE']:.4f} | "
                f"Bias={metrics['Bias']:.4f}"
            )

    group_df = pd.DataFrame(group_rows)
    group_df.to_csv(
        OUTPUT_DIR / "heldout_group_metrics.csv",
        index=False,
    )

    print("\n========== IMAGE-LEVEL PATCH METRICS ==========")

    image_rows = []

    for filename, image_df in results.groupby("filename"):
        for name in MODELS:
            metrics = calculate_metrics(
                image_df,
                f"prediction_{name}",
            )

            metrics["filename"] = filename
            metrics["model"] = name
            image_rows.append(metrics)

    image_df = pd.DataFrame(image_rows)
    image_df.to_csv(
        OUTPUT_DIR / "heldout_image_metrics.csv",
        index=False,
    )

    image_summary = (
        image_df.groupby("model")
        .agg(
            images=("filename", "nunique"),
            mean_image_MAE=("MAE", "mean"),
            std_image_MAE=("MAE", "std"),
            median_image_MAE=("MAE", "median"),
        )
        .reset_index()
    )

    image_summary.to_csv(
        OUTPUT_DIR / "heldout_image_summary.csv",
        index=False,
    )

    print(image_summary.to_string(index=False))

    print("\n========== EMPTY PATCH ANALYSIS ==========")

    empty_df = results[results["target"] == 0]
    empty_rows = []

    for name in MODELS:
        pred = empty_df[f"prediction_{name}"]

        row = {
            "model": name,
            "empty_patches": len(empty_df),
            "mean_prediction": float(pred.mean()),
            "median_prediction": float(pred.median()),
            "predictions_gt_1": int((pred > 1).sum()),
            "predictions_gt_2": int((pred > 2).sum()),
            "predictions_gt_3": int((pred > 3).sum()),
        }

        empty_rows.append(row)
        print(row)

    pd.DataFrame(empty_rows).to_csv(
        OUTPUT_DIR / "heldout_empty_patch_metrics.csv",
        index=False,
    )

    print("\n========== COMPLETED ==========")
    print("Output directory:", OUTPUT_DIR)
    print("Predictions:", prediction_path)
    print("Global metrics:", OUTPUT_DIR / "heldout_summary.csv")
    print("Group metrics:", OUTPUT_DIR / "heldout_group_metrics.csv")
    print("Image metrics:", OUTPUT_DIR / "heldout_image_metrics.csv")
    print("Image summary:", OUTPUT_DIR / "heldout_image_summary.csv")
    print("Empty patch metrics:", OUTPUT_DIR / "heldout_empty_patch_metrics.csv")


if __name__ == "__main__":
    main()
