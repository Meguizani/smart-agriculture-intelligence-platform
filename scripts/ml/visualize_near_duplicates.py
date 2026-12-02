
from pathlib import Path
from PIL import Image, ImageDraw
import imagehash

ROOT = Path("data/processed/maize_disease/grouped_v1")
OUTPUT = Path("reports/ai_crop_intelligence/duplicate_audit")
OUTPUT.mkdir(parents=True, exist_ok=True)

PAIRS = [
    (
        "Common_Rust/image (379).JPG",
        "Common_Rust/image (398).JPG",
    ),
    (
        "Common_Rust/image (815).JPG",
        "Common_Rust/image (917).JPG",
    ),
    (
        "Healthy/image (67).jpg",
        "Healthy/image (137).jpg",
    ),
    (
        "Healthy/image (724).jpg",
        "Healthy/image (440).jpg",
    ),
    (
        "Northern_Leaf_Blight/image (481).jpg",
        "Northern_Leaf_Blight/image (525).JPG",
    ),
    (
        "Healthy/image (964).jpg",
        "Healthy/image (1113).jpg",
    ),
    (
        "Northern_Leaf_Blight/image (165).jpg",
        "Northern_Leaf_Blight/image (221).JPG",
    ),
]

SPLIT_PAIRS = [
    ("train", "val"),
    ("train", "val"),
    ("train", "val"),
    ("train", "val"),
    ("train", "val"),
    ("val", "test"),
    ("val", "test"),
]

WIDTH = 320
HEIGHT = 260
HEADER = 65
ROW_HEIGHT = HEIGHT + HEADER
GAP = 15

canvas = Image.new(
    "RGB",
    (2 * WIDTH + 3 * GAP, len(PAIRS) * ROW_HEIGHT + GAP),
    "white",
)

draw = ImageDraw.Draw(canvas)

for index, (pair, splits) in enumerate(zip(PAIRS, SPLIT_PAIRS)):
    path_a = ROOT / splits[0] / pair[0]
    path_b = ROOT / splits[1] / pair[1]

    if not path_a.exists() or not path_b.exists():
        print("Missing:", path_a, path_b)
        continue

    with Image.open(path_a) as im:
        image_a = im.convert("RGB")
        hash_a = imagehash.phash(image_a)

    with Image.open(path_b) as im:
        image_b = im.convert("RGB")
        hash_b = imagehash.phash(image_b)

    distance = hash_a - hash_b

    image_a.thumbnail((WIDTH, HEIGHT))
    image_b.thumbnail((WIDTH, HEIGHT))

    y = GAP + index * ROW_HEIGHT
    x_a = GAP
    x_b = 2 * GAP + WIDTH

    draw.text(
        (x_a, y),
        f"Pair {index + 1} | {splits[0]} | {pair[0]}",
        fill="black",
    )
    draw.text(
        (x_b, y),
        f"{splits[1]} | {pair[1]}",
        fill="black",
    )

    canvas.paste(image_a, (x_a, y + HEADER))
    canvas.paste(image_b, (x_b, y + HEADER))

    draw.text(
        (x_a, y + HEADER + HEIGHT - 20),
        f"pHash distance: {distance}",
        fill="red",
    )

output_file = OUTPUT / "near_duplicate_comparison.jpg"
canvas.save(output_file, quality=95)

print("Comparison saved to:", output_file)
