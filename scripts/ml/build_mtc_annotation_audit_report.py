
from pathlib import Path
import pandas as pd

ROOT = Path.cwd()

AUDIT_DIR = (
    ROOT / "reports/mtc_normalization/error_analysis/"
    "high_resolution_audit"
)

POINTS_FILE = AUDIT_DIR / "audit_points_coordinates.csv"

PREDICTIONS_FILE = (
    ROOT / "reports/mtc_normalization/error_analysis/"
    "all_predictions_with_image_info.csv"
)

OUTPUT_DIR = AUDIT_DIR / "final_report"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    points = pd.read_csv(POINTS_FILE)
    predictions = pd.read_csv(PREDICTIONS_FILE)

    # Vérifier les modèles disponibles
    required_models = {"CNN-BN", "CNN-GN"}
    available_models = set(predictions["model"].unique())

    if not required_models.issubset(available_models):
        raise ValueError(
            f"Modèles manquants. Disponibles : {available_models}"
        )

    # Une ligne par patch et par modèle
    pred = predictions[
        predictions["model"].isin(required_models)
    ].copy()

    keys = ["filename", "x0", "y0"]

    pred_wide = pred.pivot_table(
        index=keys,
        columns="model",
        values="predicted_count",
        aggfunc="first"
    ).reset_index()

    pred_wide.columns.name = None

    pred_wide = pred_wide.rename(columns={
        "CNN-BN": "cnn_bn_prediction",
        "CNN-GN": "cnn_gn_prediction"
    })

    # Ajouter les nombres réels et les prédictions
    report = points.merge(
        pred_wide,
        left_on=["filename", "patch_x0", "patch_y0"],
        right_on=keys,
        how="left",
        validate="many_to_one"
    )

    # Vérification de cohérence
    if report["cnn_bn_prediction"].isna().any():
        raise ValueError("Prédictions CNN-BN manquantes.")

    if report["cnn_gn_prediction"].isna().any():
        raise ValueError("Prédictions CNN-GN manquantes.")

    # Colonnes de validation humaine
    report["human_validation"] = ""
    report["reviewer"] = ""
    report["comments"] = ""

    report["validation_categories"] = (
        "A=Confirmed; B=Ambiguous; "
        "C=Not identifiable; D=Unverifiable"
    )

    # Organisation des colonnes
    columns = [
        "filename",
        "patch_x0",
        "patch_y0",
        "point_number",
        "x",
        "y",
        "cnn_bn_prediction",
        "cnn_gn_prediction",
        "human_validation",
        "reviewer",
        "comments",
        "validation_categories",
        "crop_left",
        "crop_top",
        "crop_size"
    ]

    report = report[columns].sort_values(
        ["filename", "patch_x0", "patch_y0", "point_number"]
    )

    # Export CSV
    csv_path = OUTPUT_DIR / "audit_88_annotations.csv"
    report.to_csv(csv_path, index=False)

    # Résumé par patch
    summary = (
        report.groupby(
            ["filename", "patch_x0", "patch_y0"]
        )
        .agg(
            annotated_points=("point_number", "count"),
            cnn_bn=("cnn_bn_prediction", "first"),
            cnn_gn=("cnn_gn_prediction", "first")
        )
        .reset_index()
    )

    summary_path = OUTPUT_DIR / "patch_summary.csv"
    summary.to_csv(summary_path, index=False)

    # Rapport texte
    text_path = OUTPUT_DIR / "README.txt"

    with open(text_path, "w", encoding="utf-8") as f:
        f.write("MTC UAV - HUMAN ANNOTATION AUDIT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total annotations: {len(report)}\n")
        f.write(f"Total patches: {len(summary)}\n\n")

        f.write("PATCH SUMMARY\n")
        f.write("-" * 50 + "\n")

        for _, row in summary.iterrows():
            f.write(
                f"{row['filename']} | "
                f"x={row['patch_x0']} "
                f"y={row['patch_y0']} | "
                f"Points={row['annotated_points']} | "
                f"BN={row['cnn_bn']:.3f} | "
                f"GN={row['cnn_gn']:.3f}\n"
            )

        f.write("\n")
        f.write("HUMAN VALIDATION CATEGORIES\n")
        f.write("A: Confirmed visible tassel\n")
        f.write("B: Ambiguous structure\n")
        f.write("C: No identifiable tassel\n")
        f.write("D: Unverifiable\n\n")

        f.write(
            "IMPORTANT: No original annotations have been modified. "
            "Human validation fields are intentionally empty.\n"
        )

    print("=" * 60)
    print("AUDIT REPORT GENERATED")
    print("=" * 60)
    print("Annotations:", len(report))
    print("Patches:", len(summary))
    print("CSV:", csv_path)
    print("Summary:", summary_path)
    print("README:", text_path)


if __name__ == "__main__":
    main()
