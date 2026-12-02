import torch
import torch.nn as nn

from mtc_cnn_variants import ConvBlock


class MTCDualHeadCNN(nn.Module):
    """
    Dual-head CNN:
    1. Density map prediction.
    2. Direct patch count prediction.
    """

    def __init__(self, initial_count=3.127142857):
        super().__init__()

        self.encoder1 = ConvBlock(3, 16, norm="bn")
        self.encoder2 = ConvBlock(16, 32, norm="bn")
        self.encoder3 = ConvBlock(32, 64, norm="bn")

        self.pool = nn.MaxPool2d(2)

        # Density estimation branch
        self.density_head = nn.Sequential(
            ConvBlock(64, 64, norm="bn", dilation=2),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Softplus()
        )

        # Direct count regression branch
        self.count_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
            nn.Softplus()
        )

        # Initialize density output near the training mean density
        final_density = self.density_head[1]
        nn.init.normal_(final_density.weight, mean=0.0, std=0.001)
        nn.init.constant_(
            final_density.bias,
            -8.563845
        )

        # Initialize direct count output near the training mean
        final_count = self.count_head[-2]
        nn.init.normal_(final_count.weight, mean=0.0, std=0.001)

        count_bias = torch.log(
            torch.expm1(torch.tensor(float(initial_count)))
        ).item()

        nn.init.constant_(final_count.bias, count_bias)

    def forward(self, x):
        x = self.encoder1(x)
        x = self.pool(x)

        x = self.encoder2(x)
        x = self.pool(x)

        features = self.encoder3(x)

        density = self.density_head(features)
        count = self.count_head(features).squeeze(1)

        return density, count
