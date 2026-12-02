from pathlib import Path
from collections import OrderedDict
import math

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image


class MTCDensityDataset(Dataset):

    def __init__(
        self,
        root="data/external/mtc_uav/maize_tassels_counting_uav_dataset",
        manifest="data/processed/mtc_uav/patch_manifest.csv",
        points="data/processed/mtc_uav/maize_tassel_points.csv",
        split="train",
        patch_size=512,
        sigma=4.0,
        cache_size=3,
    ):
        self.root = Path(root)
        self.patch_size = patch_size
        self.sigma = sigma
        self.cache_size = cache_size
        self.cache = OrderedDict()

        self.manifest = pd.read_csv(manifest)
        self.manifest = self.manifest[
            self.manifest["split"] == split
        ].reset_index(drop=True)

        self.points = pd.read_csv(points)

        self.points_by_image = {
            name: group[["x", "y"]].to_numpy(
                dtype=np.float32
            )
            for name, group in self.points.groupby("filename")
        }

        radius = math.ceil(3 * sigma)
        axis = np.arange(-radius, radius + 1)
        xx, yy = np.meshgrid(axis, axis)

        self.radius = radius
        self.kernel = np.exp(
            -(xx**2 + yy**2) / (2 * sigma**2)
        ).astype(np.float32)

    def __len__(self):
        return len(self.manifest)

    def _get_image(self, filename):
        if filename in self.cache:
            self.cache.move_to_end(filename)
            return self.cache[filename]

        path = self.root / "images" / filename

        with Image.open(path) as img:
            image = img.convert("RGB").copy()

        self.cache[filename] = image

        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)

        return image

    def _make_density(self, local_points):
        density = np.zeros(
            (self.patch_size, self.patch_size),
            dtype=np.float32
        )

        for x, y in local_points:
            ix = int(round(x))
            iy = int(round(y))

            x0 = max(0, ix - self.radius)
            x1 = min(self.patch_size, ix + self.radius + 1)
            y0 = max(0, iy - self.radius)
            y1 = min(self.patch_size, iy + self.radius + 1)

            kx0 = x0 - (ix - self.radius)
            ky0 = y0 - (iy - self.radius)

            kernel = self.kernel[
                ky0:ky0 + y1-y0,
                kx0:kx0 + x1-x0
            ]

            density[y0:y1, x0:x1] += (
                kernel / kernel.sum()
            )

        return density

    def __getitem__(self, index):
        row = self.manifest.iloc[index]

        filename = row["filename"]
        x0 = int(row["x0"])
        y0 = int(row["y0"])

        image = self._get_image(filename)

        patch = image.crop((
            x0, y0,
            x0 + self.patch_size,
            y0 + self.patch_size
        ))

        image_array = np.asarray(
            patch,
            dtype=np.float32
        ) / 255.0

        image_array = np.ascontiguousarray(
            image_array.transpose(2, 0, 1)
        )

        original_points = self.points_by_image[filename]

        mask = (
            (original_points[:, 0] >= x0) &
            (original_points[:, 0] < x0 + self.patch_size) &
            (original_points[:, 1] >= y0) &
            (original_points[:, 1] < y0 + self.patch_size)
        )

        selected = original_points[mask]

        local_points = selected - np.array(
            [x0, y0], dtype=np.float32
        )

        density = self._make_density(local_points)

        return (
            torch.from_numpy(image_array),
            torch.from_numpy(density[None, :, :]),
            torch.tensor(float(len(local_points)))
        )
