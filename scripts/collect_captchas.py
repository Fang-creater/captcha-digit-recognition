#!/usr/bin/env python3
"""Collect captcha images from the public endpoint (images only, no account data).

    python scripts/collect_captchas.py --count 200 --out data/raw_real

The images are unlabelled. Use scripts/label_tool.py to label them, then
scripts/split_dataset.py to build deterministic splits.
"""

from __future__ import annotations

import argparse
import pathlib
import time
import urllib.request
import uuid

URL = "https://pass.hust.edu.cn/cas/code"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--out", default="data/raw_real")
    parser.add_argument("--delay", type=float, default=0.3)
    args = parser.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    saved = 0

    for index in range(args.count):
        request = urllib.request.Request(f"{URL}?r={uuid.uuid4()}", headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                data = response.read()
        except Exception as error:  # noqa: BLE001
            print(f"  ! {index + 1}: {error}")
            time.sleep(1.0)
            continue

        suffix = ".gif" if data[:6] in (b"GIF87a", b"GIF89a") else ".png"
        (out / f"captcha_{saved:05d}{suffix}").write_bytes(data)
        saved += 1
        if saved % 50 == 0:
            print(f"  collected {saved}…")
        time.sleep(args.delay)

    print(f"done: {saved} images -> {out}")
    print("next: python scripts/label_tool.py --data", out)


if __name__ == "__main__":
    main()
