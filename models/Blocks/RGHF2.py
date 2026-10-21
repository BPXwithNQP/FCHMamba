"""Pre-decoupled residual gated high-frequency compensation."""

import torch
import torch.nn.functional as F
from torch import nn


class RGHF2(nn.Module):
    """Process low- and high-frequency components before gated recombination."""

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

        self.low_path = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
        )
        self.high_path = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1, bias=True),
            nn.Sigmoid(),
        )
        self.fuse = nn.Conv2d(2 * channels, channels, 1, bias=False)
        self.gamma = nn.Parameter(
            torch.full((1, channels, 1, 1), float(gamma_init))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low = F.avg_pool2d(
            x, self.kernel, stride=1, padding=self.kernel // 2,
            count_include_pad=False,
        )
        high = x - low
        low_feature = self.low_path(low)
        high_feature = self.high_path(high)
        gate = self.gate(torch.cat([low_feature, high_feature], dim=1))
        delta = self.fuse(torch.cat([low_feature, gate * high_feature], dim=1))
        return x + self.gamma * delta
