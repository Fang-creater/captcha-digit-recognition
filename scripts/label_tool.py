#!/usr/bin/env python3
"""Minimal Tkinter labelling tool for 4-digit captchas (no extra dependencies).

    python scripts/label_tool.py --data data/raw_real --labels data/labels.csv

The HUSTPass captcha is an animated GIF: frames show the digits scrolling, so the tool
averages all frames first (same preprocessing as training). Type the four digits, press
Enter / 保存 → appended to CSV. Resumable: images already in the CSV are skipped.
Keyboard: Enter = save, Esc = skip.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import tkinter as tk
from tkinter import messagebox

from PIL import Image, ImageTk

from captcha.data import load_captcha_image

IMAGE_SUFFIXES = {".gif", ".png", ".jpg", ".jpeg", ".bmp"}


def load_labels(path: pathlib.Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    if path.exists():
        with open(path, "r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                image = (row.get("image") or "").strip()
                label = (row.get("label") or "").strip()
                if image and label:
                    labels[image] = label
    return labels


def append_label(path: pathlib.Path, image: str, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(["image", "label"])
        writer.writerow([image, label])


class Labeller:
    def __init__(self, root: tk.Tk, images: list[pathlib.Path], labels_path: pathlib.Path) -> None:
        self.root = root
        self.images = images
        self.labels_path = labels_path
        self.index = 0
        self.photo: ImageTk.PhotoImage | None = None

        root.title("4-digit captcha labelling")
        root.geometry("560x400")
        root.configure(padx=16, pady=12)

        self.image_label = tk.Label(root, bg="#f2f2f7")
        self.image_label.pack()

        self.info = tk.StringVar(value="")
        tk.Label(root, textvariable=self.info, fg="#555").pack(pady=(8, 2))

        self.entry = tk.Entry(root, font=("Consolas", 20), justify="center", width=8)
        self.entry.pack(pady=6)
        self.entry.bind("<Return>", lambda _event: self.save())
        self.entry.bind("<Escape>", lambda _event: self.skip())
        self.entry.focus_set()

        buttons = tk.Frame(root)
        buttons.pack(pady=4)
        tk.Button(buttons, text="保存并下一个 (Enter)", command=self.save).pack(side="left", padx=4)
        tk.Button(buttons, text="跳过 (Esc)", command=self.skip).pack(side="left", padx=4)

        self.show_current()

    def show_current(self) -> None:
        if self.index >= len(self.images):
            self.info.set("全部标完啦 🎉  可以关闭窗口")
            self.image_label.configure(image="")
            return
        path = self.images[self.index]
        image = load_captcha_image(path)
        image = image.resize((image.width * 4, image.height * 4), Image.NEAREST)
        self.photo = ImageTk.PhotoImage(image)
        self.image_label.configure(image=self.photo)
        self.info.set(f"{self.index + 1} / {len(self.images)} · {path.name}")
        self.entry.delete(0, "end")
        self.entry.focus_set()

    def save(self) -> None:
        if self.index >= len(self.images):
            return
        value = self.entry.get().strip()
        if len(value) != 4 or not value.isdigit():
            messagebox.showwarning("需要 4 位数字", "请输入图片里的 4 位数字（不确定就点跳过）")
            return
        append_label(self.labels_path, self.images[self.index].name, value)
        self.index += 1
        self.show_current()

    def skip(self) -> None:
        if self.index >= len(self.images):
            return
        self.index += 1
        self.show_current()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw_real")
    parser.add_argument("--labels", default="data/labels.csv")
    args = parser.parse_args()

    data_dir = pathlib.Path(args.data)
    labels_path = pathlib.Path(args.labels)
    labels = load_labels(labels_path)
    images = sorted(path for path in data_dir.glob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    pending = [path for path in images if path.name not in labels]

    if not images:
        raise SystemExit(f"no images in {data_dir}; run scripts/collect_captchas.py first")
    print(f"{len(images)} images, {len(labels)} labelled, {len(pending)} pending")

    root = tk.Tk()
    Labeller(root, pending, labels_path)
    root.mainloop()


if __name__ == "__main__":
    main()
