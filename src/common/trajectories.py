"""Turning model outputs into trajectories, and scoring them against ground truth."""

import numpy as np
import torch


def extract_best_trajectory(outputs, sequence_lengths):
    """Pick the most likely GMM mode per sample and return its trajectory.

    The heading of the selected mode is decoded from its sine and cosine
    components. Returns one dict per sample with the predicted position
    sequence, yaw sequence and (normalised) object size, truncated to the
    sample length.
    """
    params = outputs["pos_gmm_params"]

    mode_probabilities = torch.softmax(params["pi_logits"], dim=-1)
    best_modes = torch.argmax(mode_probabilities.mean(dim=1), dim=-1)

    mu_x, mu_y = params["mu_x"], params["mu_y"]
    best_x = torch.stack([mu_x[i, :, best_modes[i]] for i in range(len(best_modes))])
    best_y = torch.stack([mu_y[i, :, best_modes[i]] for i in range(len(best_modes))])

    heading = outputs["heading"]
    best_heading = torch.stack([heading[i, :, best_modes[i]] for i in range(len(best_modes))])
    yaws = torch.atan2(best_heading[..., 0], best_heading[..., 1]).unsqueeze(-1)

    positions = torch.stack([best_x, best_y], dim=-1).cpu().numpy()
    yaws = yaws.cpu().numpy()
    sizes = outputs["size"][:, 0, :].cpu().numpy()

    predictions = []
    for index, length in enumerate(sequence_lengths):
        predictions.append(
            {
                "pred_pos_sequence": positions[index, :length],
                "pred_yaw_sequence": yaws[index, :length],
                "pred_size": sizes[index],
            }
        )
    return predictions


def ade_fde(ground_truth, prediction):
    """Average and final displacement error between two ``(T, 2)`` trajectories."""
    length = min(len(ground_truth), len(prediction))
    if length == 0:
        return 0.0, 0.0
    errors = np.linalg.norm(ground_truth[:length] - prediction[:length], axis=1)
    return float(errors.mean()), float(errors[-1])
