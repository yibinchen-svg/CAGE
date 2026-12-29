"""Loss for the multi-modal trajectory model."""

import math

import torch
import torch.nn as nn

EPSILON = 1e-9


class GMMLoss(nn.Module):
    """Negative log-likelihood of the trajectory mixture plus size and heading terms.

    Positions are scored with the NLL of the predicted Gaussian mixture, while
    size and heading use a smooth L1 loss. All three terms are masked to the valid
    time steps and combined with the weights given at construction.
    """

    def __init__(self, pos_weight=1.0, size_weight=1.0, yaw_weight=1.0, num_modes=6):
        super().__init__()
        self.pos_weight = pos_weight
        self.size_weight = size_weight
        self.yaw_weight = yaw_weight
        self.num_modes = num_modes

    def forward(self, predictions, targets, mask):
        params = predictions["pos_gmm_params"]
        pos_gt = targets["pos"][..., :2]

        # Predictions and targets may differ in length; score the common prefix.
        num_steps = min(pos_gt.shape[1], params["mu_x"].shape[1])
        params = {key: value[:, :num_steps] for key, value in params.items()}
        pos_gt = pos_gt[:, :num_steps]
        valid = mask[:, :num_steps].bool()

        pos_loss = self._nll_loss(params, pos_gt, valid)

        size_pred = predictions["size"][:, :num_steps]
        size_gt = targets["size"][:, :num_steps, :2]
        size_mask = valid.unsqueeze(-1).expand_as(size_pred)
        size_loss = nn.functional.smooth_l1_loss(size_pred[size_mask], size_gt[size_mask])

        heading = predictions["heading"][:, :num_steps]
        # The thesis does not state which mode the heading loss uses; the mode is
        # picked as at inference: mean weight over time, then argmax over modes.
        mode_weights = torch.softmax(predictions["pos_gmm_params"]["pi_logits"], dim=-1)
        best_modes = torch.argmax(mode_weights.mean(dim=1), dim=-1)
        gather_index = best_modes.view(-1, 1, 1, 1).expand(-1, heading.shape[1], 1, 2)
        best_heading = torch.gather(heading, 2, gather_index).squeeze(2)

        yaw_pred = torch.atan2(best_heading[..., 0], best_heading[..., 1])
        yaw_gt = targets["yaw"][:, :num_steps, 0]
        yaw_diff = yaw_pred - yaw_gt
        yaw_diff_wrapped = torch.atan2(torch.sin(yaw_diff), torch.cos(yaw_diff))
        yaw_loss = nn.functional.smooth_l1_loss(
            yaw_diff_wrapped, torch.zeros_like(yaw_diff_wrapped), reduction="none"
        )[valid].mean()

        return (
            self.pos_weight * pos_loss
            + self.size_weight * size_loss
            + self.yaw_weight * yaw_loss
        )

    def _nll_loss(self, params, ground_truth, valid):
        """Negative log-likelihood of the mixture, averaged over valid steps."""
        weights = torch.softmax(params["pi_logits"], dim=-1)

        gt = ground_truth.unsqueeze(2).expand(-1, -1, self.num_modes, -1)
        gt_x, gt_y = gt[..., 0], gt[..., 1]

        mu_x, mu_y = params["mu_x"], params["mu_y"]
        sigma_x = params["sigma_x"] + EPSILON
        sigma_y = params["sigma_y"] + EPSILON
        rho = torch.clamp(params["rho"], -1 + EPSILON, 1 - EPSILON)

        norm_x = (gt_x - mu_x) / sigma_x
        norm_y = (gt_y - mu_y) / sigma_y
        exponent = (norm_x**2 + norm_y**2 - 2 * rho * norm_x * norm_y) / (2 * (1 - rho**2))
        normalisation = 1.0 / (2 * math.pi * sigma_x * sigma_y * torch.sqrt(1 - rho**2))

        density = normalisation * torch.exp(-exponent)
        likelihood = torch.sum(weights * density, dim=-1)
        nll = -torch.log(likelihood + EPSILON)

        if valid.any():
            return nll[valid].mean()
        return torch.tensor(0.0, device=ground_truth.device)
