from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, ImageDraw
from matplotlib.widgets import Button


ROOT = Path(__file__).resolve().parents[2]

BASE = (
    ROOT / "reports/ai_crop_intelligence/"
    "background_ablation/sam2_12_images"
)

REVIEW = BASE / "review"

OUTPUT = (
    ROOT / "reports/ai_crop_intelligence/"
    "background_ablation/manual_masks"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

VALIDATION_FILE = REVIEW / "manual_mask_validation.csv"

TARGETS = [
    "Gray_Leaf_Spot_01",
    "Healthy_01",
    "Northern_Leaf_Blight_01",
    "Northern_Leaf_Blight_03",
]

validation = pd.read_csv(VALIDATION_FILE)

samples = pd.read_csv(
    ROOT / "reports/ai_crop_intelligence/"
    "background_ablation/segmentation_sample_report.csv"
)

images = []

for image_id in TARGETS:
    row = samples[samples["image_id"] == image_id]

    if row.empty:
        raise ValueError(f"Image introuvable : {image_id}")

    original_path = ROOT / row.iloc[0]["source_image"]

    mask_path = REVIEW / f"{image_id}_selected_mask.png"

    if not original_path.exists() or not mask_path.exists():
        raise FileNotFoundError(
            f"Fichier manquant pour {image_id}"
        )

    original = np.array(
        Image.open(original_path).convert("RGB")
    )

    mask = np.array(
        Image.open(mask_path).convert("L")
    )

    if original.shape[:2] != mask.shape:
        raise ValueError(f"Dimensions incompatibles : {image_id}")

    images.append({
        "id": image_id,
        "original": original,
        "mask": (mask > 127).astype(np.uint8) * 255,
    })


class MaskEditor:
    def __init__(self):
        self.index = 0
        self.radius = 5
        self.mode = "add"
        self.dirty = False
        self.last_point = None
        self.drawing = False

        self.fig, self.axes = plt.subplots(
            1, 3, figsize=(15, 6)
        )

        plt.subplots_adjust(
            bottom=0.20,
            wspace=0.15
        )

        self.ax_original, self.ax_overlay, self.ax_mask = self.axes

        self.fig.canvas.mpl_connect(
            "button_press_event", self.on_press
        )
        self.fig.canvas.mpl_connect(
            "motion_notify_event", self.on_motion
        )
        self.fig.canvas.mpl_connect(
            "button_release_event", self.on_release
        )
        self.fig.canvas.mpl_connect(
            "key_press_event", self.on_key
        )

        self.status = self.fig.text(
            0.5, 0.10, "",
            ha="center", fontsize=10
        )

        # Visible navigation and save buttons
        ax_previous = self.fig.add_axes([0.20, 0.145, 0.16, 0.045])
        ax_save = self.fig.add_axes([0.42, 0.145, 0.16, 0.045])
        ax_next = self.fig.add_axes([0.64, 0.145, 0.16, 0.045])

        self.btn_previous = Button(ax_previous, "Previous Image")
        self.btn_save = Button(ax_save, "Save Mask")
        self.btn_next = Button(ax_next, "Next Image")

        self.btn_previous.on_clicked(self.previous_image)
        self.btn_save.on_clicked(self.on_save_button)
        self.btn_next.on_clicked(self.on_next_button)

        self.fig.text(
            0.5, 0.045,
            "Left click: add | Right click: erase | "
            "+/-: brush size | A/E: mode | "
            "S: save | N: next | Q: quit",
            ha="center", fontsize=9
        )

        self.draw()

    def current(self):
        return images[self.index]

    def paint(self, x, y, previous=None):
        image = self.current()

        mask_image = Image.fromarray(image["mask"])
        draw = ImageDraw.Draw(mask_image)

        x = int(round(x))
        y = int(round(y))

        value = 255 if self.mode == "add" else 0
        r = self.radius

        if previous is not None:
            px, py = previous
            draw.line(
                [(px, py), (x, y)],
                fill=value,
                width=2 * r
            )

        draw.ellipse(
            [x-r, y-r, x+r, y+r],
            fill=value
        )

        image["mask"] = np.array(mask_image)
        self.dirty = True

        self.draw()

    def on_press(self, event):
        if event.inaxes != self.ax_original:
            return

        if event.xdata is None or event.ydata is None:
            return

        if event.button == 1:
            self.mode = "add"
        elif event.button == 3:
            self.mode = "erase"
        else:
            return

        self.drawing = True
        self.last_point = (
            event.xdata,
            event.ydata
        )

        self.paint(*self.last_point)

    def on_motion(self, event):
        if not self.drawing:
            return

        if event.inaxes != self.ax_original:
            return

        if event.xdata is None or event.ydata is None:
            return

        point = (event.xdata, event.ydata)

        self.paint(*point, previous=self.last_point)
        self.last_point = point

    def on_release(self, event):
        self.drawing = False
        self.last_point = None

    def save(self):
        image = self.current()

        path = OUTPUT / f"{image['id']}_manual_mask.png"

        Image.fromarray(image["mask"]).save(path)

        self.dirty = False

        print(f"[SAVED] {path}")

        self.draw()

    def on_save_button(self, event):
        self.save()

    def on_next_button(self, event):
        self.next_image()

    def previous_image(self, event=None):
        if self.dirty:
            print("Sauvegarde requise avant de changer d'image.")
            return

        if self.index > 0:
            self.index -= 1
            self.draw()

    def on_save_button(self, event):
        self.save()

    def on_next_button(self, event):
        self.next_image()

    def previous_image(self, event=None):
        if self.dirty:
            print("Sauvegarde requise avant de changer d'image.")
            return

        if self.index > 0:
            self.index -= 1
            self.draw()

    def next_image(self):
        if self.dirty:
            print(
                "Sauvegarde requise : appuie sur S "
                "avant de passer à l'image suivante."
            )
            return

        if self.index < len(images) - 1:
            self.index += 1
            self.draw()
        else:
            print("Toutes les images ont été parcourues.")

    def draw(self):
        image = self.current()

        original = image["original"]
        mask = image["mask"]

        overlay = original.astype(np.float32).copy()

        selected = mask > 127

        # Visualisation du masque en rouge
        overlay[selected] = (
            0.55 * overlay[selected]
            + 0.45 * np.array([255, 0, 0])
        )

        self.ax_original.clear()
        self.ax_overlay.clear()
        self.ax_mask.clear()

        self.ax_original.imshow(original)
        self.ax_overlay.imshow(
            np.clip(overlay, 0, 255).astype(np.uint8)
        )
        self.ax_mask.imshow(mask, cmap="gray", vmin=0, vmax=255)

        self.ax_original.set_title("Original - Draw here")
        self.ax_overlay.set_title("Mask overlay")
        self.ax_mask.set_title("Binary mask")

        for ax in self.axes:
            ax.axis("off")

        ratio = np.mean(mask > 127) * 100

        state = "UNSAVED CHANGES" if self.dirty else "Saved/current"

        self.status.set_text(
            f"{image['id']} | "
            f"Image {self.index + 1}/{len(images)} | "
            f"Brush: {self.radius}px | "
            f"Mode: {self.mode.upper()} | "
            f"Foreground: {ratio:.1f}% | {state}"
        )

        self.fig.suptitle(
            "SAIP - Manual SAM2 Mask Correction",
            fontsize=14
        )

        self.fig.canvas.draw_idle()

    def on_key(self, event):
        if event.key in ["+", "="]:
            self.radius = min(30, self.radius + 1)

        elif event.key in ["-", "_"]:
            self.radius = max(1, self.radius - 1)

        elif event.key.lower() == "a":
            self.mode = "add"

        elif event.key.lower() == "e":
            self.mode = "erase"

        elif event.key.lower() == "s":
            self.save()
            return

        elif event.key.lower() == "n":
            self.next_image()
            return

        elif event.key.lower() == "q":
            if self.dirty:
                print(
                    "Attention : modifications non sauvegardées. "
                    "Appuie sur S avant de quitter."
                )
                return

            plt.close(self.fig)
            return

        self.draw()


if __name__ == "__main__":
    print("\nSAIP - MANUAL MASK EDITOR")
    print("Images à corriger :", len(images))
    print("Sortie :", OUTPUT)
    print("\nRaccourcis :")
    print("  Clic gauche : conserver la zone")
    print("  Clic droit  : supprimer la zone")
    print("  + / -       : modifier le pinceau")
    print("  A           : mode ajout")
    print("  E           : mode suppression")
    print("  S           : sauvegarder")
    print("  N           : image suivante")
    print("  Q           : quitter")

    editor = MaskEditor()
    plt.show()
