import torch
import torch.nn.functional as F


def compute_mtc_loss(
    predicted_density,
    density_targets,
    counts,
    density_weight=5.0,
    consistency_weight=0.1,
    empty_weight=0.05,
):
    density_loss = (
        F.mse_loss(predicted_density, density_targets)
        * (128 * 128)
    )

    integrated_counts = predicted_density.sum(
        dim=(1, 2, 3)
    )

    consistency_loss = F.smooth_l1_loss(
        integrated_counts,
        counts
    )

    empty_mask = counts == 0

    if empty_mask.any():
        empty_predictions = integrated_counts[empty_mask]

        empty_loss = torch.mean(
            empty_predictions ** 2
        )
    else:
        empty_loss = predicted_density.new_zeros(())

    total_loss = (
        density_weight * density_loss
        + consistency_weight * consistency_loss
        + empty_weight * empty_loss
    )

    return {
        "loss": total_loss,
        "density_loss": density_loss,
        "consistency_loss": consistency_loss,
        "empty_loss": empty_loss,
        "integrated_counts": integrated_counts,
    }
