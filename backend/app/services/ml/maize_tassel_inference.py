import os
import math
import io
import base64

import numpy as np
import torch
import torch.nn as nn

from PIL import Image, ImageOps


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, norm="bn", dilation=1):
        super().__init__()

        def make_norm(channels):
            if norm == "bn":
                return nn.BatchNorm2d(channels)
            if norm == "gn":
                return nn.GroupNorm(8, channels)
            if norm == "none":
                return nn.Identity()
            raise ValueError(f"Unknown normalization: {norm}")

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, 3,
                padding=dilation, dilation=dilation,
                bias=(norm == "none"),
            ),
            make_norm(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels, out_channels, 3,
                padding=dilation, dilation=dilation,
                bias=(norm == "none"),
            ),
            make_norm(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class MTCDensityOnlyCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder1 = ConvBlock(3, 16, norm="bn")
        self.encoder2 = ConvBlock(16, 32, norm="bn")
        self.encoder3 = ConvBlock(32, 64, norm="bn")

        self.pool = nn.MaxPool2d(2)

        self.density_head = nn.Sequential(
            ConvBlock(64, 64, norm="bn", dilation=2),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Softplus(),
        )

    def forward(self, x):
        x = self.pool(self.encoder1(x))
        x = self.pool(self.encoder2(x))
        x = self.encoder3(x)
        return self.density_head(x)


class MaizeTasselInference:
    PATCH_SIZE = 512
    STRIDE = 384
    DENSITY_SCALE = 4

    def __init__(self):
        self.device = torch.device("cpu")
        torch.set_num_threads(4)

        checkpoint_path = os.getenv(
            "MTC_CHECKPOINT_PATH",
            "/models/density_empty_005_best.pth",
        )

        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                f"MTC checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )

        self.model = MTCDensityOnlyCNN().to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    @staticmethod
    def _positions(length):
        if length <= 512:
            return [0]

        positions = list(range(0, length - 512 + 1, 384))
        last = length - 512

        if positions[-1] != last:
            positions.append(last)

        # Density map coordinates correspond to 4 input pixels.
        positions = sorted(set((p // 4) * 4 for p in positions))
        return positions

    @torch.inference_mode()
    def predict(self, image_bytes: bytes):
        with Image.open(io.BytesIO(image_bytes)) as source:
            image = source.convert("RGB")

        width, height = image.size

        if width < 32 or height < 32:
            raise ValueError("Image dimensions are too small.")

        if width * height > 100_000_000:
            raise ValueError("Image exceeds the 100-megapixel limit.")

        density_width = math.ceil(width / 4)
        density_height = math.ceil(height / 4)

        density_sum = np.zeros(
            (density_height, density_width), dtype=np.float32
        )
        density_weights = np.zeros_like(density_sum)

        x_positions = self._positions(width)
        y_positions = self._positions(height)

        for y0 in y_positions:
            for x0 in x_positions:
                patch = image.crop((x0, y0, x0 + 512, y0 + 512))

                if patch.size != (512, 512):
                    patch = ImageOps.pad(
                        patch,
                        (512, 512),
                        method=Image.Resampling.BILINEAR,
                    )

                array = np.asarray(patch, dtype=np.float32) / 255.0
                array = np.ascontiguousarray(array.transpose(2, 0, 1))

                tensor = torch.from_numpy(array).unsqueeze(0).to(self.device)
                predicted_density = self.model(tensor)[0, 0]

                density = predicted_density.cpu().numpy()

                dx = x0 // 4
                dy = y0 // 4
                valid_w = min(128, density_width - dx)
                valid_h = min(128, density_height - dy)

                if valid_w <= 0 or valid_h <= 0:
                    continue

                density_sum[
                    dy:dy + valid_h, dx:dx + valid_w
                ] += density[:valid_h, :valid_w]

                density_weights[
                    dy:dy + valid_h, dx:dx + valid_w
                ] += 1.0

        density_map = density_sum / np.maximum(density_weights, 1.0)
        predicted_count = float(density_map.sum())

        # Generate a visual density overlay.
        normalized = density_map / max(float(density_map.max()), 1e-8)
        heat = np.zeros(
            (density_height, density_width, 3), dtype=np.uint8
        )
        heat[..., 0] = np.clip(normalized * 255 * 2, 0, 255)
        heat[..., 1] = np.clip((normalized - 0.35) * 255 * 1.5, 0, 255)
        heat[..., 2] = np.clip((normalized - 0.75) * 255 * 4, 0, 255)

        heat_image = Image.fromarray(heat).resize(
            (width, height), Image.Resampling.BILINEAR
        )

        original = image.convert("RGBA")
        overlay = heat_image.convert("RGBA")
        overlay.putalpha(100)

        result_image = Image.alpha_composite(original, overlay).convert("RGB")

        output = io.BytesIO()
        result_image.save(output, format="JPEG", quality=85)

        overlay_base64 = base64.b64encode(output.getvalue()).decode("ascii")

        return {
            "predicted_count": round(predicted_count, 2),
            "image_width": width,
            "image_height": height,
            "patch_count": len(x_positions) * len(y_positions),
            "model": "MTCDensityOnlyCNN",
            "checkpoint": "density_empty_005_best.pth",
            "overlay_base64": overlay_base64,
        }


_inference_service = None


def get_maize_tassel_model():
    global _inference_service

    if _inference_service is None:
        _inference_service = MaizeTasselInference()

    return _inference_service
