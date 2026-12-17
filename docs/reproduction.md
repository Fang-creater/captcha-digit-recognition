# Reproduction

## Environment

- Python 3.10+; PyTorch 2.x; CPU is enough for this model (a GPU is faster but not required).
- Core ML conversion only on macOS (`coremltools`); CI uses `macos-14`.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## 1. Collect real captchas (small, throttled)

```bash
python scripts/collect_captchas.py --count 200 --out data/raw_real
```

## 2. Label them (human step)

```bash
python scripts/label_tool.py --data data/raw_real --labels data/labels.csv
```

Run the Tkinter window, type four digits per image (frames are averaged), press Enter to save. Resumable at any time.
For best results label at least ~300 images; 800–1500 gives tighter confidence intervals.

## 3. Synthetic pre-training data

```bash
python scripts/make_synthetic.py --count 20000 --out data/synthetic
```

## 4. Deterministic splits

```bash
python scripts/split_dataset.py
```

The script prints real/synthetic counts per split and whether a real test holdout exists.

## 5. Train

```bash
python -m captcha.train --config configs/default.yaml
```

Outputs: `runs/best.pt`, `runs/metrics.json`. Training a few epochs on a small dataset takes minutes on
CPU; the default config is a starting point, not a tuned recipe.

## 6. Evaluate

```bash
python -m captcha.evaluate --config configs/default.yaml --checkpoint runs/best.pt --output runs/eval.json
```

## 7. Core ML export

Local (macOS) or GitHub Actions → "Export Core ML" workflow:

```bash
python -m captcha.export_onnx --checkpoint runs/best.pt --output runs/model.onnx
python deploy/coreml/convert.py --checkpoint runs/best.pt --output runs/model.mlpackage
```

## 8. CPU model-inference benchmark

```bash
python scripts/benchmark_inference.py --checkpoint runs/final/best.pt \
  --batch-sizes 1 8 16 32 --threads 1 --output runs/benchmark.json
```

The report measures only the neural-network forward pass. It does not include decoding an image or
averaging the frames of an animated GIF. Record the output JSON together with any latency or throughput
claim, since CPU model, operating system, PyTorch version, and the chosen thread count affect the result.

## Reproducibility rules

- Never train on the real test split; don't tune hyperparameters against it repeatedly.
- Record the commit hash, config file, seed and dataset size together with every reported number.
- Report real and synthetic test metrics separately.
