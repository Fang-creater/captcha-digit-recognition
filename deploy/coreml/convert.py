"""Convert a trained checkpoint to Core ML (run on macOS, e.g. a GitHub Actions runner).

    python deploy/coreml/convert.py --checkpoint runs/export/best.pt --output runs/export/model.mlpackage

Requires `coremltools`, which only supports macOS/Linux. On Windows this script should be run
through the "Export Core ML" GitHub Actions workflow instead.

`coremltools` is macOS-only for this project's conversion workflow and is not installed on Windows.
"""

from __future__ import annotations

import argparse
import pathlib

import torch

from captcha.model import CaptchaCNN


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/export/best.pt")
    parser.add_argument("--output", default="runs/export/model.mlpackage")
    parser.add_argument("--height", type=int, default=58)
    parser.add_argument("--width", type=int, default=90)
    args = parser.parse_args()

    try:
        # noinspection PyUnresolvedReferences,PyPackageRequirements
        import coremltools as ct  # type: ignore[reportMissingImports]  # macOS-only dependency
    except ImportError as error:  # pragma: no cover - macOS-only dependency
        raise SystemExit(
            "coremltools is required and only supports macOS/Linux; "
            "run the 'Export Core ML' GitHub Actions workflow instead."
        ) from error

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    digits = checkpoint.get("digits", 3)
    model = CaptchaCNN(width=checkpoint["width"], dropout=checkpoint["dropout"], digits=digits)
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
    mlmodel.short_description = "3-digit captcha recogniser (three 10-way heads)"
    mlmodel.author = "Fang-creater"
    mlmodel.license = "MIT"

    output = pathlib.Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(output))
    print(f"saved Core ML model -> {output}")


if __name__ == "__main__":
    main()
