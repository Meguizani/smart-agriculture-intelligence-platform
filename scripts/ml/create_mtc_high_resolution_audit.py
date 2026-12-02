
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path.cwd()

DATASET_ROOT = (
    ROOT / "data/external/mtc_uav/"
    "maize_tassels_counting_uav_dataset"
)

MANIFEST = ROOT / "data/processed/mtc_uav/patch_manifest.csv"
ANNOTATIONS = ROOT / "data/processed/mtc_uav/maize_tassel_points.csv"

OUTPUT = (
    ROOT / "reports/mtc_normalization/error_analysis/"
    "high_resolution_audit"
)

CROP_SIZE = 192
COLUMNS = 4
HEADER_HEIGHT = 28

TARGETS = [
    ("DJI_0727 (2).JPG", 3840, 768),
    ("DJI_0917 (2).JPG", 768, 2688),
    ("DJI_0612.JPG", 1536, 1536),
    ("DJI_0807 (2).JPG", 3072, 768),
    ("DJI_0701.JPG", 3072, 2688),
    ("DJI_0926.JPG", 0, 1152),
]


def find_image(filename):
    matches = list(DATASET_ROOT.rglob(filename))

    if not matches:
        raise FileNotFoundError(
            f"Image introuvable : {filename}"
        )

    if len(matches) > 1:
        print(f"Attention : plusieurs fichiers pour {filename}")
        for match in matches:
            print("  ", match)

    return matches[0]


def load_font(size=14):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def draw_cross(draw, x, y, number, radius=9):
    draw.line(
        (x - radius, y - radius, x + radius, y + radius),
        fill="red",
        width=3
    )
    draw.line(
        (x - radius, y + radius, x + radius, y - radius),
        fill="red",
        width=3
    )
    draw.text(
        (x + 8, y - 16),
        str(number),
        fill="yellow",
        stroke_width=2,
        stroke_fill="black"
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST)
    annotations = pd.read_csv(ANNOTATIONS)

    audit_rows = []

    for filename, x0, y0 in TARGETS:
        print(f"\nProcessing: {filename}, x={x0}, y={y0}")

        patch_rows = manifest[
            (manifest["filename"] == filename)
            & (manifest["split"] == "val")
            & (manifest["x0"] == x0)
            & (manifest["y0"] == y0)
        ]

        if len(patch_rows) != 1:
            raise ValueError(
                f"Patch non trouvé ou non unique : "
                f"{filename}, {x0}, {y0}"
            )

        patch = patch_rows.iloc[0]

        image_path = find_image(filename)
        image = Image.open(image_path).convert("RGB")

        width = int(patch["width"])
        height = int(patch["height"])

        points = annotations[
            (annotations["filename"] == filename)
            & (annotations["x"] >= x0)
            & (annotations["x"] < x0 + width)
            & (annotations["y"] >= y0)
            & (annotations["y"] < y0 + height)
        ].copy().reset_index(drop=True)

        expected_count = int(patch["point_count"])

        if len(points) != expected_count:
            raise ValueError(
                f"Incohérence pour {filename}: "
                f"manifest={expected_count}, "
                f"annotations={len(points)}"
            )

        folder_name = (
            Path(filename).stem
            + f"_x{x0}_y{y0}"
        )

        output_dir = OUTPUT / folder_name
        output_dir.mkdir(parents=True, exist_ok=True)

        # 1. Vue complète du patch avec annotations numérotées
        overview = image.crop(
            (x0, y0, x0 + width, y0 + height)
        )

        draw = ImageDraw.Draw(overview)

        for index, point in points.iterrows():
            px = int(round(point["x"] - x0))
            py = int(round(point["y"] - y0))
            draw_cross(draw, px, py, index + 1)

        overview.save(output_dir / "overview_annotated.png")

        # 2. Gros plans individuels autour de chaque point
        tiles = []

        for index, point in points.iterrows():
            px = int(round(point["x"]))
            py = int(round(point["y"]))

            left = max(0, px - CROP_SIZE // 2)
            top = max(0, py - CROP_SIZE // 2)
            right = min(image.width, left + CROP_SIZE)
            bottom = min(image.height, top + CROP_SIZE)

            # Ajuster le crop aux limites de l'image
            left = max(0, right - CROP_SIZE)
            top = max(0, bottom - CROP_SIZE)

            crop = image.crop((left, top, right, bottom))

            # Fond noir si le crop touche un bord de l'image
            tile = Image.new(
                "RGB",
                (CROP_SIZE, CROP_SIZE + HEADER_HEIGHT),
                "black"
            )

            tile.paste(crop, (0, HEADER_HEIGHT))

            crop_draw = ImageDraw.Draw(tile)
            crop_draw.text(
                (5, 5),
                f"Point {index + 1}",
                fill="white",
                font=load_font(14)
            )

            center_x = px - left
            center_y = py - top + HEADER_HEIGHT

            draw_cross(
                crop_draw,
                center_x,
                center_y,
                index + 1,
                radius=7
            )

            tiles.append(tile)

            audit_rows.append({
                "filename": filename,
                "patch_x0": x0,
                "patch_y0": y0,
                "point_number": index + 1,
                "x": point["x"],
                "y": point["y"],
                "crop_left": left,
                "crop_top": top,
                "crop_size": CROP_SIZE
            })

        # 3. Planche de tous les gros plans
        if tiles:
            rows = (len(tiles) + COLUMNS - 1) // COLUMNS

            sheet = Image.new(
                "RGB",
                (
                    COLUMNS * CROP_SIZE,
                    rows * (CROP_SIZE + HEADER_HEIGHT)
                ),
                "#333333"
            )

            for i, tile in enumerate(tiles):
                col = i % COLUMNS
                row = i // COLUMNS

                sheet.paste(
                    tile,
                    (
                        col * CROP_SIZE,
                        row * (CROP_SIZE + HEADER_HEIGHT)
                    )
                )

            sheet.save(output_dir / "point_details.png")

        print(f"  Points: {len(points)}")
        print(f"  Image: {image_path}")
        print(f"  Output: {output_dir}")

    # 4. Export des coordonnées
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(
        OUTPUT / "audit_points_coordinates.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("HIGH-RESOLUTION AUDIT GENERATED")
    print("Output:", OUTPUT)
    print("Total points:", len(audit_df))
    print("=" * 60)


if __name__ == "__main__":
    main()
