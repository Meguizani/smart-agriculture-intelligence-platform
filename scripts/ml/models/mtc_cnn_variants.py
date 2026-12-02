
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels,
                 norm="bn", dilation=1):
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
                in_channels,
                out_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=(norm == "none")
            ),
            make_norm(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=(norm == "none")
            ),
            make_norm(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class MTCDensityCNNVariant(nn.Module):
    def __init__(self, norm="bn"):
        super().__init__()

        self.encoder1 = ConvBlock(3, 16, norm)
        self.encoder2 = ConvBlock(16, 32, norm)
        self.encoder3 = ConvBlock(32, 64, norm)

        self.pool = nn.MaxPool2d(2)

        self.regression = nn.Sequential(
            ConvBlock(64, 64, norm, dilation=2),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Softplus()
        )

        final_conv = self.regression[1]
        nn.init.zeros_(final_conv.weight)
        nn.init.constant_(final_conv.bias, -8.6)

    def forward(self, x):
        x = self.encoder1(x)
        x = self.pool(x)

        x = self.encoder2(x)
        x = self.pool(x)

        x = self.encoder3(x)

        return self.regression(x)


class MTCDensityCNN_BN(MTCDensityCNNVariant):
    def __init__(self):
        super().__init__(norm="bn")


class MTCDensityCNN_NoBN(MTCDensityCNNVariant):
    def __init__(self):
        super().__init__(norm="none")


class MTCDensityCNN_GN(MTCDensityCNNVariant):
    def __init__(self):
        super().__init__(norm="gn")


def count_parameters(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
