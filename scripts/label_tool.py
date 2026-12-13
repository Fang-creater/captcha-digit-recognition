#!/usr/bin/env python3
"""Human-in-the-loop labelling tool (Gradio).

    pip install -e ".[label]"
    python scripts/label_tool.py --data data/raw_real --labels data/labels.csv

Flow: show one unlabelled image, type the 4 digits, press Enter/保存 → appended to CSV.
Progress is resumable: images already present in the CSV are skipped.
"""

from __future__ import annotations

import argparse
import csv
import pathlib

import gradio as gr

IMAGE_SUFFIXES = {".gif", ".png", ".jpg", ".jpeg", ".bmp"}


def load_labels(path: pathlib.Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    if path.exists():
        with open(path, "r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("image") and row.get("label"):
                    labels[row["image"].strip()] = row["label"].strip()
    return labels


def save_label(path: pathlib.Path, image: str, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if write_header:
            writer.writerow(["image", "label"])
        writer.writerow([image, label])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw_real")
    parser.add_argument("--labels", default="data/labels.csv")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    data_dir = pathlib.Path(args.data)
    labels_path = pathlib.Path(args.labels)
    images = sorted(
        path for path in data_dir.glob("*") if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        raise SystemExit(f"no images in {data_dir}; run scripts/collect_captchas.py first")

    labels = load_labels(labels_path)
    pending = [path for path in images if path.name not in labels]
    print(f"{len(images)} images, {len(labels)} labelled, {len(pending)} pending")

    state = {"index": 0, "saved": 0}

    def current() -> tuple[str, str]:
        if state["index"] >= len(pending):
            return "", "全部标完了 🎉"
        path = pending[state["index"]]
        return str(path), f"{state['index'] + 1}/{len(pending)} · {path.name}"

    def submit(label: str):
        if state["index"] >= len(pending):
            return current()[0], current()[1], ""
        label = (label or "").strip()
        if len(label) != 4 or not label.isdigit():
            return current()[0], "需要 4 位数字", label
        path = pending[state["index"]]
        save_label(labels_path, path.name, label)
        state["index"] += 1
        state["saved"] += 1
        image, info = current()
        return image, info, ""

    def skip():
        state["index"] += 1
        image, info = current()
        return image, info, ""

    with gr.Blocks(title="4-digit captcha labelling") as demo:
        gr.Markdown(
            "## 4-digit captcha labelling\n"
            "看图片，输入 4 位数字，回车保存。已保存的会跳过；`跳过` 不写标签。"
        )
        image_path, info = current()
        image_box = gr.Image(value=image_path, type="filepath", label="验证码")
        status = gr.Markdown(info)
        textbox = gr.Textbox(label="4 位数字", max_lines=1, placeholder="例如 8610")
        with gr.Row():
            save_button = gr.Button("保存并下一个", variant="primary")
            skip_button = gr.Button("跳过")
        textbox.submit(submit, inputs=[textbox], outputs=[image_box, status, textbox])
        save_button.click(submit, inputs=[textbox], outputs=[image_box, status, textbox])
        skip_button.click(skip, inputs=[], outputs=[image_box, status, textbox])

    demo.launch(server_port=args.port)


if __name__ == "__main__":
    main()
