from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import math

ROOT = Path.cwd()

IMAGE_DIR = ROOT / "data/external/mtc_uav/maize_tassels_counting_uav_dataset/images"
MANIFEST = ROOT / "data/processed/mtc_uav/patch_manifest.csv"
OUTPUT_DIR = ROOT / "reports/mtc_sampling/audit_50"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Charger les patches
df = pd.read_csv(MANIFEST)

# Sélectionner uniquement les patches vides de validation
empty = df[
    (df["split"] == "val") &
    (df["point_count"] == 0)
].copy()

print(f"Nombre total de patches vides en validation : {len(empty)}")

# Échantillonnage reproductible
sample = empty.sample(n=min(50, len(empty)), random_state=123).reset_index(drop=True)

sample.to_csv(OUTPUT_DIR / "sampled_patches.csv", index=False)

# Générer une planche de visualisation
cols = 5
rows = math.ceil(len(sample) / cols)

fig, axes = plt.subplots(rows, cols, figsize=(20, rows * 3.2))
axes = axes.flatten()

for i, row in sample.iterrows():
    filename = row["filename"]
    x0 = int(row["x0"])
    y0 = int(row["y0"])

    image = Image.open(IMAGE_DIR / filename).convert("RGB")
    patch = image.crop((x0, y0, x0 + 512, y0 + 512))

    axes[i].imshow(patch)
    axes[i].set_title(
        f"#{i+1} | {filename}\n({x0}, {y0})",
        fontsize=7
    )
    axes[i].axis("off")

for ax in axes[len(sample):]:
    ax.axis("off")

plt.suptitle(
    "Audit visuel — 50 patches de validation avec zéro annotation",
    fontsize=16
)
plt.tight_layout()

output = OUTPUT_DIR / "empty_patches_50.png"
plt.savefig(output, dpi=160, bbox_inches="tight")
plt.close()

print(f"Image sauvegardée : {output}")
print(f"CSV sauvegardé : {OUTPUT_DIR / 'sampled_patches.csv'}")
