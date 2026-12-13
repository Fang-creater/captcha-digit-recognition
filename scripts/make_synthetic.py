#!/usr/bin/env python3
"""Generate labelled synthetic captchas (digits only) for pre-training / augmentation.

    python scripts/make_synthetic.py --count 20000 --out data/synthetic

Design: white background, four coloured digits with random fonts/sizes/offsets/rotations,
occasional overlap, a few noise lines and dots (approximating the averaged GIF frames).
NOT a substitute for real data — always report real-test accuracy separately.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WIDTH, HEIGHT = 90, 58
FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "C:/Windows/Fonts/timesbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/verdanab.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def load_fonts() -> list:
    fonts: list = []
    for candidate in FONT_CANDIDATES:
        path = pathlib.Path(candidate)
        if not path.exists():
            continue
        for size in (22, 25, 28, 31):
            try:
                fonts.append(ImageFont.truetype(str(path), size))
            except OSError:
                continue
    if not fonts:
        fonts = [ImageFont.load_default() for _ in range(4)]
    return fonts


def random_color() -> tuple[int, int, int]:
    palette = [
        (60, 60, 60), (0, 120, 60), (150, 40, 40), (20, 70, 160),
        (120, 60, 160), (170, 100, 0), (0, 120, 140),
    ]
    base = random.choice(palette)
    red, green, blue = (
        min(255, max(0, channel + random.randint(-20, 20))) for channel in base
    )
    return int(red), int(green), int(blue)


def render_digit(digit: str, font, color: tuple[int, int, int]) -> Image.Image:
    canvas = Image.new("RGBA", (44, 44), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 2), digit, font=font, fill=color + (255,))
    angle = random.uniform(-18, 18)
    return canvas.rotate(angle, resample=Image.BICUBIC)


def make_image(fonts: list, width: int, height: int) -> tuple[Image.Image, str]:
    image = Image.new("RGB", (width, height), (255, 255, 255))
    digits = [str(random.randint(0, 9)) for _ in range(4)]
    x = random.randint(6, max(7, width // 8))

    for digit in digits:
        glyph = render_digit(digit, random.choice(fonts), random_color())
        y = random.randint(8, 14)
        image.paste(glyph, (x, y), glyph)
        x += random.randint(15, max(16, width // 5))

    # decoy tiny digit (like the small superscript noise in the real captcha)
    if random.random() < 0.5:
        decoy_font = random.choice(fonts)
        decoy = render_digit(str(random.randint(0, 9)), decoy_font, (180, 180, 180))
        decoy = decoy.resize((18, 18), Image.BILINEAR)
        image.paste(decoy, (random.randint(5, max(6, width - 25)), random.randint(0, 8)), decoy)

    draw = ImageDraw.Draw(image)
    # hollow ellipse decoys: the real averaged captcha has several of these
    for _ in range(random.randint(2, 5)):
        left = random.randint(0, width - 12)
        top = random.randint(0, height - 10)
        draw.ellipse(
            [left, top, left + random.randint(8, 14), top + random.randint(6, 12)],
            outline=(random.randint(170, 220),) * 3,
            width=1,
        )

    for _ in range(random.randint(0, 2)):
        draw.line(
            [
                (random.randint(0, width), random.randint(0, height)),
                (random.randint(0, width), random.randint(0, height)),
            ],
            fill=(random.randint(160, 220),) * 3,
            width=1,
        )
    for _ in range(random.randint(5, 20)):
        draw.point((random.randint(0, width - 1), random.randint(0, height - 1)), fill=(120, 120, 120))

    if random.random() < 0.3:
        image = image.filter(ImageFilter.GaussianBlur(0.4))

    array = np.asarray(image).astype(np.int16)
    array += np.random.normal(0, 4, array.shape).astype(np.int16)
    image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGB")
    return image, "".join(digits)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=20000)
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--height", type=int, default=HEIGHT)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fonts = load_fonts()

    rows: list[tuple[str, str]] = []
    for index in range(args.count):
        image, label = make_image(fonts, args.width, args.height)
        path = out / f"syn_{index:06d}.png"
        image.save(path)
        rows.append((str(path), label))
        if (index + 1) % 2000 == 0:
            print(f"  generated {index + 1}…")

    with open(out / "labels.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "label"])
        writer.writerows(rows)

    print(f"done: {len(rows)} synthetic images -> {out}")


if __name__ == "__main__":
    main()
