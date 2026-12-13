"""Export a trained checkpoint to ONNX for later Core ML conversion.

    python -m captcha.export_onnx --checkpoint runs/best.pt --output runs/model.onnx
"""

from __future__ import annotations

import argparse

import torch

from .model import CaptchaCNN


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/best.pt")
    parser.add_argument("--output", default="runs/model.onnx")
    parser.add_argument("--height", type=int, default=58)
    parser.add_argument("--width", type=int, default=90)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    digits = checkpoint.get("digits", 3)
    model = CaptchaCNN(width=checkpoint["width"], dropout=checkpoint["dropout"], digits=digits)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    dummy = torch.randn(1, 3, args.height, args.width)
    torch.onnx.export(
        model,
        dummy,
        args.output,
        input_names=["image"],
        output_names=["digits_logits"],
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"exported ONNX model -> {args.output}")


if __name__ == "__main__":
    main()
