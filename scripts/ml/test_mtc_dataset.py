import sys
sys.path.insert(0, "scripts/ml")

import torch
from torch.utils.data import DataLoader
from datasets.mtc_density_dataset import MTCDensityDataset

for split in ["train", "val"]:
    dataset = MTCDensityDataset(split=split)

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0
    )

    images, densities, counts = next(iter(loader))

    print(f"\n========== {split.upper()} ==========")
    print("Dataset size:", len(dataset))
    print("Images shape:", images.shape)
    print("Density shape:", densities.shape)
    print("Counts:", counts.tolist())
    print("Density sums:", densities.sum(dim=(1, 2, 3)).tolist())
    print("RAM batch tensors:", (
        images.nelement() * images.element_size()
        + densities.nelement() * densities.element_size()
    ) / 1024**2, "MB")
