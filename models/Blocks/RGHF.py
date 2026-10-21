"""Residual gated high-frequency compensation."""

import torch
import torch.nn.functional as F
from torch import nn


class RGHF(nn.Module):
    """Extract local high-frequency evidence and inject it through a gate."""

    def __init__(
        self,
        channels: int,
        stage_idx: int = 1,
        low_pass_kernel: int | None = None,
        gamma_init: float = 0.1,
        **_: object,
    ) -> None:
        super().__init__()
        kernel = low_pass_kernel or (5 if stage_idx <= 2 else 3)
        self.kernel = kernel if kernel % 2 else kernel + 1

        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1, bias=True),
            nn.Sigmoid(),
        )
        self.gamma = nn.Parameter(
            torch.full((1, channels, 1, 1), float(gamma_init))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = F.avg_pool2d(
            x, self.kernel, stride=1, padding=self.kernel // 2,
            count_include_pad=False,
        )
        high = x - low
        spatial = self.spatial_gate(torch.cat([low, high], dim=1))
        channel = self.channel_gate(high.abs())
        return x + self.gamma * spatial * channel * high
