"""Evaluation metrics for fixed-length digit captchas."""

from __future__ import annotations

import torch


def decode(logits: torch.Tensor) -> torch.Tensor:
    """[B, N, 10] -> [B, N] predicted digits."""
    return logits.argmax(dim=2)


def sequence_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    predictions = decode(logits)
    correct = (predictions == targets).all(dim=1).float().mean().item()
    return correct


def per_digit_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> list[float]:
    predictions = decode(logits)
    return (predictions == targets).float().mean(dim=0).tolist()


def confusion_matrices(logits: torch.Tensor, targets: torch.Tensor) -> list[list[list[int]]]:
    predictions = decode(logits)
    matrices = []
    for position in range(logits.size(1)):
        matrix = [[0] * 10 for _ in range(10)]
        for predicted, actual in zip(predictions[:, position].tolist(), targets[:, position].tolist()):
            matrix[actual][predicted] += 1
        matrices.append(matrix)
    return matrices
