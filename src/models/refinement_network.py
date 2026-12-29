"""Refinement network: BEV backbone, prompt encoder and the prediction heads."""

import math

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

PARAMS_PER_MODE = 6  # mu_x, mu_y, sigma_x, sigma_y, rho, pi_logit


class BEVEncoder(nn.Module):
    """Convolutional backbone that turns one BEV raster into a feature map.

    A fixed sinusoidal encoding of the raster coordinates is added to the
    output, so the transformer stages can tell positions apart.
    """

    def __init__(self, in_channels=6, out_channels=768):
        super().__init__()
        self.out_channels = out_channels
        self.channel_proj = nn.Conv2d(in_channels, 64, kernel_size=1)
        self.encoder = nn.Sequential(
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.Conv2d(512, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def sinusoidal_position_encoding(self, height, width, device):
        half_dim = self.out_channels // 2
        div_term = torch.exp(
            torch.arange(0, half_dim, 2, device=device).float() * (-math.log(10000.0) / half_dim)
        )
        pos_y = torch.arange(height, dtype=torch.float32, device=device).unsqueeze(1)
        pos_x = torch.arange(width, dtype=torch.float32, device=device).unsqueeze(1)

        pe_y = torch.zeros(height, half_dim, device=device)
        pe_x = torch.zeros(width, half_dim, device=device)
        pe_y[:, 0::2], pe_y[:, 1::2] = torch.sin(pos_y * div_term), torch.cos(pos_y * div_term)
        pe_x[:, 0::2], pe_x[:, 1::2] = torch.sin(pos_x * div_term), torch.cos(pos_x * div_term)

        pe = torch.cat(
            [pe_y[:, None, :].expand(-1, width, -1), pe_x[None, :, :].expand(height, -1, -1)],
            dim=-1,
        )
        return pe.permute(2, 0, 1).contiguous()

    def forward(self, bev_frame):
        features = self.encoder(self.channel_proj(bev_frame))
        _, _, height, width = features.shape
        position = self.sinusoidal_position_encoding(height, width, bev_frame.device)
        return features + position.unsqueeze(0)


class SpatialEncoder(nn.Module):
    """Self-attention over the flattened BEV tokens of a single frame."""

    def __init__(self, hidden_dim, num_layers=1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=8, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, tokens):
        return self.encoder(tokens)


class SpatialTemporalEncoder(nn.Module):
    """Self-attention across frames, applied to the per-frame prompt features."""

    def __init__(self, hidden_dim, num_layers=4):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=8, batch_first=True)
        self.temporal_encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, features):
        return self.temporal_encoder(features)


class PromptTransformerDecoder(nn.Module):
    """Reads the BEV tokens of one frame with the prompt as query."""

    def __init__(self, hidden_dim, num_layers=1):
        super().__init__()
        layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=8, batch_first=True, dim_feedforward=2048
        )
        self.transformer_decoder = nn.TransformerDecoder(layer, num_layers=num_layers)

    def forward(self, bev_tokens, prompts):
        return self.transformer_decoder(tgt=prompts, memory=bev_tokens)


class PromptEncoder(nn.Module):
    """Builds the query that conditions the decoder on one sample.

    The query fuses the object size with the (padded) reference trajectory: the
    trajectory is encoded by an LSTM, the size by an MLP.
    """

    def __init__(self, hidden_dim=768, size_dim=2, location_dim=2, lstm_layers=2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.size_encoder = nn.Sequential(
            nn.Linear(size_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
        )
        self.location_encoder = nn.LSTM(
            input_size=location_dim, hidden_size=hidden_dim, num_layers=lstm_layers, batch_first=True
        )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.learnable_query = nn.Parameter(torch.randn(1, 1, hidden_dim))

    def forward(self, input_size, input_location, location_mask=None):
        size_embed = self.size_encoder(input_size)
        uv_coords = input_location[:, :, :2]

        if location_mask is not None and location_mask.any():
            lengths = location_mask.sum(dim=1).cpu()
            packed = pack_padded_sequence(uv_coords, lengths, batch_first=True, enforce_sorted=False)
            _, (hidden, _) = self.location_encoder(packed)
        else:
            _, (hidden, _) = self.location_encoder(uv_coords)

        trajectory_embed = hidden[-1]
        fused = self.fusion_mlp(torch.cat([trajectory_embed, size_embed], dim=-1))
        return self.learnable_query + fused.unsqueeze(1)


class MLPHead(nn.Module):
    """Two-layer head used by the size head and by each per-mode head."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Linear(input_dim // 2, output_dim),
        )

    def forward(self, features):
        return self.fc(features)


class ModeMLPHead(nn.Module):
    """N independent MLP heads stacked along the mode axis.

    Every mode owns its own weights, so the modes stay one-to-one aligned with
    the heads that consume them. The output is ``(batch, steps, modes, out)``.
    """

    def __init__(self, input_dim, output_dim, num_modes=6):
        super().__init__()
        self.num_modes = num_modes
        self.heads = nn.ModuleList([MLPHead(input_dim, output_dim) for _ in range(num_modes)])

    def forward(self, features):
        return torch.stack([head(features) for head in self.heads], dim=2)


class GMMHead(nn.Module):
    """Predicts one bivariate Gaussian per mode and time step.

    Per mode a dedicated MLP emits ``(mu_x, mu_y, sigma_x, sigma_y, rho, pi_logit)``.
    Sigmas are exponentiated to stay positive, the correlation is squashed into
    (-1, 1) with tanh, and the mixture weights are left as logits.
    """

    def __init__(self, input_dim, num_modes=6):
        super().__init__()
        self.num_modes = num_modes
        self.predictors = ModeMLPHead(input_dim, PARAMS_PER_MODE, num_modes=num_modes)

    def forward(self, features):
        params = self.predictors(features)

        return {
            "mu_x": params[..., 0],
            "mu_y": params[..., 1],
            "sigma_x": torch.exp(params[..., 2]),
            "sigma_y": torch.exp(params[..., 3]),
            "rho": torch.tanh(params[..., 4]),
            "pi_logits": params[..., 5],
        }


class HeadingHead(nn.Module):
    """Orientation sequence per mode, given as sine and cosine components.

    The heads are one-to-one aligned with the location modes, so the heading of
    the selected mode can be retrieved at inference time.
    """

    def __init__(self, input_dim, num_modes=6):
        super().__init__()
        self.num_modes = num_modes
        self.predictors = ModeMLPHead(input_dim, 2, num_modes=num_modes)

    def forward(self, features):
        return self.predictors(features)


class BEVSpatialTemporalModel(nn.Module):
    """Predicts object trajectories from a short sequence of BEV rasters.

    Every frame is encoded on its own, read by the sample prompt, and the
    resulting per-frame features are attended over time before the heads
    predict a mixture of trajectories, the paired heading of each mode and size.
    """

    def __init__(self, input_channels=6, hidden_dim=768, num_frames=9, num_modes=6):
        super().__init__()
        self.num_frames = num_frames
        self.hidden_dim = hidden_dim

        self.backbone = BEVEncoder(input_channels, hidden_dim)
        self.spatial_encoder = SpatialEncoder(hidden_dim, num_layers=1)
        self.prompt_embedder = PromptEncoder(hidden_dim=hidden_dim)
        self.prompt_decoder = PromptTransformerDecoder(hidden_dim, num_layers=1)
        self.spatial_temporal_encoder = SpatialTemporalEncoder(hidden_dim, num_layers=4)

        self.gmm_head = GMMHead(hidden_dim, num_modes=num_modes)
        self.heading_head = HeadingHead(hidden_dim, num_modes=num_modes)
        self.size_head = MLPHead(hidden_dim, 2)

        self.frame_pos_embed = nn.Parameter(torch.randn(1, num_frames, hidden_dim))

    def forward(self, bev_frames, input_size, input_location, location_mask=None):
        _, num_steps, _, _, _ = bev_frames.shape
        prompts = self.prompt_embedder(input_size, input_location, location_mask)

        frame_features = []
        for step in range(num_steps):
            bev_tokens = self.backbone(bev_frames[:, step]).flatten(2).transpose(1, 2)
            bev_tokens = self.spatial_encoder(bev_tokens)
            frame_features.append(self.prompt_decoder(bev_tokens, prompts).mean(dim=1))

        features = torch.stack(frame_features, dim=1)
        features = features + self.frame_pos_embed[:, :num_steps, :]
        encoded = self.spatial_temporal_encoder(features)

        return {
            "pos_gmm_params": self.gmm_head(encoded),
            "heading": self.heading_head(encoded),
            "size": self.size_head(encoded),
        }


def build_model(input_channels=6, hidden_dim=768, num_frames=9, num_modes=6):
    """Model with the hyper-parameters used throughout the experiments."""
    return BEVSpatialTemporalModel(
        input_channels=input_channels, hidden_dim=hidden_dim, num_frames=num_frames, num_modes=num_modes
    )
