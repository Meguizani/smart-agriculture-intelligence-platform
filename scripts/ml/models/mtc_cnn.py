
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Two convolution layers with BatchNorm and ReLU."""

    def __init__(self, in_channels, out_channels, dilation=1):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class MTCDensityCNN(nn.Module):
    """
    Lightweight CNN for maize tassel density estimation.

    Input:  [B, 3, 512, 512]
    Output: [B, 1, 128, 128]
    """

    def __init__(self):
        super().__init__()

        self.encoder1 = ConvBlock(3, 16)
        self.encoder2 = ConvBlock(16, 32)
        self.encoder3 = ConvBlock(32, 64)

        self.pool = nn.MaxPool2d(2)

        self.regression = nn.Sequential(
            ConvBlock(64, 64, dilation=2),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Softplus()
        )

        # Initialize the final convolution to produce a low initial density.
        final_conv = self.regression[1]
        nn.init.zeros_(final_conv.weight)
        nn.init.constant_(final_conv.bias, -8.6)

    def forward(self, x):
        x = self.encoder1(x)
        x = self.pool(x)

        x = self.encoder2(x)
        x = self.pool(x)

        x = self.encoder3(x)

        density = self.regression(x)

        return density


def density_target_to_low_resolution(target, factor=4):
    """
    Downsample density maps while preserving their total count.

    Input:  [B, 1, 512, 512]
    Output: [B, 1, 128, 128]
    """
    return F.avg_pool2d(target, kernel_size=factor) * (factor ** 2)


def count_from_density(density):
    """Estimate the number of tassels from a density map."""
    return density.sum(dim=(1, 2, 3))
