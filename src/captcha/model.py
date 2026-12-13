"""A small CNN with fixed-length digit heads (HUSTPass captcha is 4 digits)."""

from __future__ import annotations

import torch
from torch import nn


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CaptchaCNN(nn.Module):
    """Shared convolutional trunk + N independent 10-way classification heads."""

    def __init__(self, width: int = 64, dropout: float = 0.1, digits: int = 4) -> None:
        super().__init__()
        self.digits = digits
        self.features = nn.Sequential(
            conv_block(3, width // 2),
            conv_block(width // 2, width),
            conv_block(width, width * 2),
            conv_block(width * 2, width * 3),
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 3))
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(width * 3 * 2 * 3, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.heads = nn.ModuleList([nn.Linear(256, 10) for _ in range(digits)])

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.pool(self.features(images))
        features = self.shared(features)
        logits = torch.stack([head(features) for head in self.heads], dim=1)  # [B, N, 10]
        return logits
