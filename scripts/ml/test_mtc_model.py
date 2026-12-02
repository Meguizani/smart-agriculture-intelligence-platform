
import torch

from models.mtc_cnn import (
    MTCDensityCNN,
    density_target_to_low_resolution,
    count_from_density
)

from datasets.mtc_density_dataset import MTCDensityDataset


def main():
    torch.set_num_threads(4)

    device = torch.device("cpu")

    dataset = MTCDensityDataset(split="train")

    image, target, count = dataset[0]

    images = image.unsqueeze(0).to(device)
    targets = target.unsqueeze(0).to(device)
    counts = torch.tensor([count], dtype=torch.float32)

    model = MTCDensityCNN().to(device)

    model.eval()

    with torch.no_grad():
        predicted_density = model(images)

        low_res_target = density_target_to_low_resolution(
            targets
        )

        predicted_count = count_from_density(
            predicted_density
        )

        target_count = count_from_density(
            low_res_target
        )

    print("========== MTC MODEL TEST ==========")
    print("Device:", device)
    print("Input shape:", images.shape)
    print("Original target shape:", targets.shape)
    print("Reduced target shape:", low_res_target.shape)
    print("Prediction shape:", predicted_density.shape)

    print("Original count:", counts.tolist())
    print("Reduced target count:", target_count.tolist())
    print("Predicted count:", predicted_count.tolist())

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Model parameters:", f"{parameters:,}")
    print("Model test completed.")


if __name__ == "__main__":
    main()
