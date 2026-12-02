from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "scripts" / "ml"))

from datasets.mtc_density_dataset import MTCDensityDataset
from models.mtc_cnn import MTCDensityCNN, count_from_density

torch.set_num_threads(4)
DEVICE = torch.device("cpu")

checkpoint = ROOT / "checkpoints/mtc_uav/sampling/balanced.pth"

# Reconstruct the same fixed validation subset.
dataset = MTCDensityDataset(split="val")
rng = np.random.default_rng(42)

indices = rng.choice(
    len(dataset),
    size=1000,
    replace=False
).tolist()

# Validation index 85 belongs to batch 42.
batch_number = 42

loader = DataLoader(
    Subset(dataset, indices[batch_number * 2:batch_number * 2 + 2]),
    batch_size=2,
    shuffle=False,
    num_workers=0
)

images, densities, counts = next(iter(loader))
images = images.to(DEVICE)

print("Validation subset indices:",
      indices[batch_number * 2:batch_number * 2 + 2])
print("True counts:", counts.tolist())


def inspect_mode(mode):
    model = MTCDensityCNN().to(DEVICE)

    state = torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True
    )
    model.load_state_dict(state)

    captured = {}
    handles = []

    def make_hook(name):
        def hook(module, inputs, output):
            x = output.detach()
            captured[name] = {
                "mean": x.mean().item(),
                "std": x.std(unbiased=False).item(),
                "min": x.min().item(),
                "max": x.max().item(),
            }
        return hook

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            handles.append(
                module.register_forward_hook(make_hook(name))
            )

    if mode == "eval":
        model.eval()
    else:
        model.train()

    with torch.no_grad():
        output = model(images)
        counts_pred = count_from_density(output)

    for handle in handles:
        handle.remove()

    print(f"\n========== {mode.upper()} MODE ==========")

    for name, stats in captured.items():
        print(
            f"{name:35s} "
            f"mean={stats['mean']:10.5f} "
            f"std={stats['std']:10.5f} "
            f"min={stats['min']:10.5f} "
            f"max={stats['max']:10.5f}"
        )

    print("Predicted counts:", counts_pred.cpu().tolist())

    del model, state


inspect_mode("eval")
inspect_mode("train")

print("\n========== INSPECTION COMPLETED ==========")
