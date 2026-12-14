#!/usr/bin/env python3
"""Collect captcha images from the public endpoint (images only, no account data).

    python scripts/collect_captchas.py --count 200 --out data/raw_real

New files continue after the highest existing index, so collecting in several sessions does
not overwrite earlier samples. The images are unlabelled; use scripts/label_tool.py.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import time
import urllib.request
import uuid

URL = "https://pass.hust.edu.cn/cas/code"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def next_index(out: pathlib.Path) -> int:
    highest = -1
    for path in out.glob("captcha_*"):
        match = re.match(r"captcha_(\d+)", path.stem)
        if match:
            highest = max(highest, int(match.group(1)))
    return highest + 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--out", default="data/raw_real")
    parser.add_argument("--delay", type=float, default=0.3)
    args = parser.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index = next_index(out)
    saved = 0

    for _ in range(args.count):
        request = urllib.request.Request(f"{URL}?r={uuid.uuid4()}", headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                data = response.read()
        except Exception as error:  # noqa: BLE001
            print(f"  ! failed: {error}")
            time.sleep(1.0)
            continue

        suffix = ".gif" if data[:6] in (b"GIF87a", b"GIF89a") else ".png"
        path = out / f"captcha_{index:05d}{suffix}"
        path.write_bytes(data)
        index += 1
        saved += 1
        if saved % 100 == 0:
            print(f"  collected {saved}…")
        time.sleep(args.delay)

    print(f"done: {saved} images -> {out}")
    print("next: python scripts/label_tool.py --data", out)


if __name__ == "__main__":
    main()
