from pathlib import Path
import ast

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "reports/ai_crop_intelligence/background_ablation_100"
MANIFEST = BASE / "sample_100_manifest.csv"
OUTPUT = BASE / "manual_prompts.csv"

SAMPLE = (
    pd.read_csv(MANIFEST)
    .groupby("class", sort=True)
    .head(3)
    .reset_index(drop=True)
)

if OUTPUT.exists():
    saved = pd.read_csv(OUTPUT)
    saved_ids = set(saved["image_id"])
else:
    saved = pd.DataFrame()
    saved_ids = set()

records = saved.to_dict("records") if not saved.empty else []

for _, row in SAMPLE.iterrows():
    image_id = row["image_id"]

    if image_id in saved_ids:
        continue

    image_path = ROOT / row["image_path"]
    image = Image.open(image_path).convert("RGB")

    positive = []
    negative = []
    finished = {"value": False}

    fig, ax = plt.subplots(figsize=(9, 8))
    plt.subplots_adjust(bottom=0.16)

    def refresh():
        ax.clear()
        ax.imshow(image)
        ax.set_title(
            f"{row['class']} | {image_id}\n"
            "Left click: positive | Right click: negative"
        )
        ax.axis("off")

        if positive:
            ax.scatter(
                [p[0] for p in positive],
                [p[1] for p in positive],
                c="lime", edgecolors="black", s=65,
                label="Positive"
            )

        if negative:
            ax.scatter(
                [p[0] for p in negative],
                [p[1] for p in negative],
                c="red", edgecolors="white", s=65,
                label="Negative"
            )

        if positive or negative:
            ax.legend(loc="lower right")

        fig.canvas.draw_idle()

    def on_click(event):
        if event.inaxes != ax or event.xdata is None:
            return

        point = (round(event.xdata), round(event.ydata))

        if event.button == 1:
            positive.append(point)
        elif event.button == 3:
            negative.append(point)

        refresh()

    def on_key(event):
        if event.key == "u":
            if negative:
                negative.pop()
            elif positive:
                positive.pop()
            refresh()

        elif event.key == "r":
            positive.clear()
            negative.clear()
            refresh()

        elif event.key == "enter":
            if len(positive) < 2:
                print("Add at least two positive points.")
                return

            records.append({
                "image_id": image_id,
                "class": row["class"],
                "image_path": row["image_path"],
                "positive_points": str(positive),
                "negative_points": str(negative),
                "status": "ANNOTATED"
            })

            pd.DataFrame(records).to_csv(OUTPUT, index=False)
            print(f"[SAVED] {image_id}")
            finished["value"] = True
            plt.close(fig)

        elif event.key == "q":
            finished["value"] = True
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)

    refresh()
    plt.show(block=True)

    if not finished["value"]:
        break

    if len(records) and records[-1]["image_id"] == image_id:
        continue

    # Q was pressed: stop without losing previous annotations.
    if len(records) == 0 or records[-1]["image_id"] != image_id:
        break

print("\nAnnotation progress:")
print(f"{len(records)} / {len(SAMPLE)} images annotated")
print("Output:", OUTPUT)
