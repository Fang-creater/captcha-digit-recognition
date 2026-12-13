# Results

This file is filled by experiments. The **real test set** is the only authoritative metric.

## Baseline vs CNN

| Model / training data | Whole-string acc | Per-digit acc | Test set | Notes |
|---|---|---|---|---|
| iOS Vision OCR (no training) | TBD | TBD | real | baseline on the same protocol |
| Tesseract (no training) | TBD | TBD | real | optional baseline |
| CNN, synthetic only | TBD | TBD | real | sim-to-real gap |
| CNN, synthetic + real fine-tune | TBD | TBD | real | target model |

## Ablations

| Variant | Whole-string | Δ | Comment |
|---|---|---|---|
| baseline CNN | TBD | — | |
| + colour-channel split input | TBD | | coloured digits on white background |
| + stronger augmentation | TBD | | |
| wider trunk (w=96) | TBD | | latency trade-off |

## Deployment

| Item | Value |
|---|---|
| Core ML package size | TBD |
| iPhone latency (per image, median) | TBD |
| Quantised size / accuracy | TBD |

## Error analysis

TBD: paste 5–10 misclassified examples with predicted vs true labels and describe patterns
(overlapping digits, confusable pairs 6/8, 1/7, decoy glyph, colour saturation issues).

## How to fill

```bash
python -m captcha.evaluate --config configs/default.yaml --checkpoint runs/best.pt --output runs/eval.json
```

Copy the JSON numbers into the tables above. Always include the test-set size and the commit hash.
