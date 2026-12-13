"""Dataset and PIL-based transforms for fixed-length digit captchas (4 digits).

The HUSTPass captcha is an **animated GIF**: each frame shows only part of the code as the
digits scroll horizontally. Averaging the frames reveals all four digits; `load_captcha_image`
does that before augmentation.

Transforms are implemented with Pillow + NumPy (no torchvision dependency), which keeps the
project installable in slim environments and makes augmentation easy to reason about.
"""

from __future__ import annotations

import csv
import pathlib
import random
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageSequence
from torch.utils.data import Dataset


def load_captcha_image(path: str | pathlib.Path) -> Image.Image:
    """Load a captcha, averaging all GIF frames (scrolling digits → one composite image)."""
    with Image.open(path) as image:
        frames = [frame.convert("RGB") for frame in ImageSequence.Iterator(image)]
    if len(frames) <= 1:
        return frames[0]

    arrays = np.stack([np.asarray(frame, dtype=np.float32) for frame in frames], axis=0)
    averaged = np.clip(arrays.mean(axis=0), 0, 255).astype(np.uint8)
    return Image.fromarray(averaged, mode="RGB")


class CaptchaDataset(Dataset):
    """Reads a CSV with columns `path,label` (label is a fixed-length digit string)."""

    def __init__(
        self,
        csv_path: str | pathlib.Path,
        root: str | pathlib.Path = ".",
        transform: Any = None,
        width: int = 90,
        height: int = 58,
        length: int = 4,
    ) -> None:
        self.root = pathlib.Path(root)
        self.transform = transform or CaptchaTransform(width=width, height=height, train=False)
        self.length = length
        self.rows: list[tuple[str, str]] = []

        with open(csv_path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                path = (row.get("path") or "").strip()
                label = (row.get("label") or "").strip()
                if not path or not label:
                    continue
                if len(label) != self.length or not label.isdigit():
                    raise ValueError(f"bad label {label!r} in {csv_path}")
                self.rows.append((path, label))

        if not self.rows:
            raise ValueError(f"no samples in {csv_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        relative, label = self.rows[index]
        path = pathlib.Path(relative)
        if not path.is_absolute():
            path = self.root / path
        sample = self.transform(load_captcha_image(path))
        target = torch.tensor([int(char) for char in label], dtype=torch.long)
        return sample, target


class CaptchaTransform:
    """Resize + (optional) affine / colour jitter + normalise to [-1, 1]."""

    def __init__(
        self,
        width: int = 90,
        height: int = 58,
        train: bool = False,
        rotation: float = 0.0,
        translate: float = 0.0,
        scale_min: float = 1.0,
        scale_max: float = 1.0,
        color_jitter: float = 0.0,
    ) -> None:
        self.width = width
        self.height = height
        self.train = train
        self.rotation = rotation
        self.translate = translate
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.color_jitter = color_jitter

    def __call__(self, image: Image.Image) -> torch.Tensor:
        if self.train:
            image = self._random_affine(image)
            image = self._random_color(image)
        image = image.resize((self.width, self.height), Image.BILINEAR)
        array = np.asarray(image).astype(np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        return (tensor - 0.5) / 0.5

    def _random_affine(self, image: Image.Image) -> Image.Image:
        if self.scale_min < self.scale_max:
            scale = random.uniform(self.scale_min, self.scale_max)
            resized = image.resize(
                (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                Image.BILINEAR,
            )
            image = _center_crop_or_pad(resized, self.width, self.height)

        if self.rotation:
            image = image.rotate(
                random.uniform(-self.rotation, self.rotation),
                resample=Image.BILINEAR,
                fillcolor=(255, 255, 255),
            )

        if self.translate:
            dx = random.uniform(-self.translate, self.translate) * self.width
            dy = random.uniform(-self.translate, self.translate) * self.height
            image = image.transform(
                (self.width, self.height),
                Image.AFFINE,
                (1, 0, dx, 0, 1, dy),
                resample=Image.BILINEAR,
                fillcolor=(255, 255, 255),
            )
        return image

    def _random_color(self, image: Image.Image) -> Image.Image:
        if not self.color_jitter:
            return image
        jitter = self.color_jitter
        image = ImageEnhance.Brightness(image).enhance(random.uniform(1 - jitter, 1 + jitter))
        image = ImageEnhance.Contrast(image).enhance(random.uniform(1 - jitter, 1 + jitter))
        image = ImageEnhance.Color(image).enhance(random.uniform(1 - jitter, 1 + jitter))
        return image


def _center_crop_or_pad(image: Image.Image, width: int, height: int) -> Image.Image:
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    left = max(0, (image.width - width) // 2)
    top = max(0, (image.height - height) // 2)
    cropped = image.crop((left, top, left + min(width, image.width), top + min(height, image.height)))
    canvas.paste(cropped, ((width - cropped.width) // 2, (height - cropped.height) // 2))
    return canvas


def build_transforms(cfg: Any, train: bool) -> CaptchaTransform:
    augmentation = cfg.augmentation if train else None
    return CaptchaTransform(
        width=cfg.data.width,
        height=cfg.data.height,
        train=train,
        rotation=getattr(augmentation, "rotation", 0.0) if augmentation else 0.0,
        translate=getattr(augmentation, "translate", 0.0) if augmentation else 0.0,
        scale_min=getattr(augmentation, "scale_min", 1.0) if augmentation else 1.0,
        scale_max=getattr(augmentation, "scale_max", 1.0) if augmentation else 1.0,
        color_jitter=getattr(augmentation, "color_jitter", 0.0) if augmentation else 0.0,
    )
