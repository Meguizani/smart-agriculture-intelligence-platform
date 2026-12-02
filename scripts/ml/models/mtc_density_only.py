import torch.nn as nn
from mtc_cnn_variants import ConvBlock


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
            nn.Softplus()
        )

    def forward(self, x):
        x = self.encoder1(x)
        x = self.pool(x)

        x = self.encoder2(x)
        x = self.pool(x)

        x = self.encoder3(x)

        return self.density_head(x)
