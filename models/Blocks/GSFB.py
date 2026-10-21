"""Gated skip fusion block."""

import torch
import torch.nn.functional as F
from torch import nn


class ChannelRecalibration(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.mlp(x)


class GSFB(nn.Module):
    """Select useful skip features and merge them with decoder features."""

    def __init__(
        self,
        in_channel: int,
        out_channel: int,
        gate_reduction: int = 2,
        residual_gamma_init: float = 0.1,
        learnable_residual: bool = True,
        channel_reduction: int = 4,
        **_: object,
    ) -> None:
        super().__init__()
        hidden = max(out_channel // gate_reduction, 16)

        self.decoder_align = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 1, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True),
        )
        self.skip_align = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, 1, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True),
        )
        self.channel_recalibration = ChannelRecalibration(
            out_channel, channel_reduction
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2 * out_channel, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, 3, padding=1),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channel),
            nn.ReLU(inplace=True),
        )

        gamma = torch.tensor(float(residual_gamma_init))
        if learnable_residual:
            self.gamma = nn.Parameter(gamma)
        else:
            self.register_buffer("gamma", gamma)

    def forward(
        self, decoder_feature: torch.Tensor, skip_feature: torch.Tensor
    ) -> torch.Tensor:
        if decoder_feature.shape[-2:] != skip_feature.shape[-2:]:
            decoder_feature = F.interpolate(
                decoder_feature,
                size=skip_feature.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        decoder = self.decoder_align(decoder_feature)
        skip = self.channel_recalibration(self.skip_align(skip_feature))
        mask = self.spatial_gate(torch.cat([decoder, skip], dim=1))
        fused = decoder + self.gamma * self.refine(mask * skip)
        return F.interpolate(
            fused, scale_factor=2, mode="bilinear", align_corners=False
        )
