import torch
import sys

sys.path.insert(0, "scripts/ml")

from models.mtc_cnn_variants import (
    MTCDensityCNN_BN,
    MTCDensityCNN_NoBN,
    MTCDensityCNN_GN,
    count_parameters
)

torch.set_num_threads(4)

models = {
    "CNN-BN": MTCDensityCNN_BN(),
    "CNN-NoBN": MTCDensityCNN_NoBN(),
    "CNN-GN": MTCDensityCNN_GN()
}

x = torch.rand(2, 3, 512, 512)

print("\n========== ARCHITECTURE TEST ==========")

for name, model in models.items():
    model.eval()

    with torch.no_grad():
        output = model(x)

    print(f"\n{name}")
    print("Parameters:", count_parameters(model))
    print("Input:", tuple(x.shape))
    print("Output:", tuple(output.shape))
    print("Output finite:", torch.isfinite(output).all().item())
    print("Output minimum:", output.min().item())
    print("Output maximum:", output.max().item())

    assert output.shape == (2, 1, 128, 128)
    assert torch.isfinite(output).all()

print("\nAll architecture tests passed.")
