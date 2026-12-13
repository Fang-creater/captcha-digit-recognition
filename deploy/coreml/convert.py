"""Convert a trained checkpoint to Core ML (run on macOS, e.g. a GitHub Actions runner).

    python deploy/coreml/convert.py --checkpoint runs/export/best.pt --output runs/export/model.mlpackage

Output: an mlpackage whose input is a 1x3x58x90 RGB image and whose output is 1x4x10 digit logits.
The iOS app can take argmax over the last axis for the four digits.
"""

from __future__ import annotations

import argparse
import pathlib

import coremltools as ct
import torch

from captcha.model import CaptchaCNN


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/export/best.pt")
    parser.add_argument("--output", default="runs/export/model.mlpackage")
    parser.add_argument("--height", type=int, default=58)
    parser.add_argument("--width", type=int, default=90)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = CaptchaCNN(width=checkpoint["width"], dropout=checkpoint["dropout"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    example = torch.randn(1, 3, args.height, args.width)
    traced = torch.jit.trace(model, example)

    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(
                name="image",
                shape=(1, 3, args.height, args.width),
                color_layout=ct.colorlayout.RGB,
            )
        ],
        outputs=[ct.TensorType(name="digits_logits")],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS16,
    )
    mlmodel.short_description = "4-digit captcha recogniser (four 10-way heads)"
    mlmodel.author = "Fang-creater"
    mlmodel.license = "MIT"

    output = pathlib.Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(output))
    print(f"saved Core ML model -> {output}")


if __name__ == "__main__":
    main()
