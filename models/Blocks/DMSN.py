"""Directional multi-scale semantic neck."""

import torch
from torch import nn


class DMSN(nn.Module):
    """Aggregate horizontal and vertical context at the deepest stage."""

    def __init__(
        self,
        channels: int,
        reduction: int = 4,
        gamma_init: float = 0.05,
        **_: object,
    ) -> None:
        super().__init__()
        hidden = max(channels // reduction, 16)

        self.reduce = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GroupNorm(1, hidden),
            nn.GELU(),
        )
        self.horizontal = nn.Conv2d(
            hidden, hidden, kernel_size=(1, 5), padding=(0, 2),
            groups=hidden, bias=False,
        )
        self.vertical = nn.Conv2d(
            hidden, hidden, kernel_size=(5, 1), padding=(2, 0),
            groups=hidden, bias=False,
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(2 * hidden, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.gamma = nn.Parameter(
            torch.full((1, channels, 1, 1), float(gamma_init))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.reduce(x)
        directional = torch.cat(
            [self.horizontal(z), self.vertical(z)], dim=1
        )
        return x + self.gamma * self.fuse(directional)
