"""Load YAML configs into a dotted-access namespace."""

from __future__ import annotations

import pathlib
import random
from types import SimpleNamespace
from typing import Any

import numpy as np
import yaml


def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _wrap(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_wrap(item) for item in value]
    return value


def load_config(path: str | pathlib.Path) -> SimpleNamespace:
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return _wrap(raw)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # tools like split_dataset do not need torch
        pass
