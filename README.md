# Four-digit CAPTCHA recognition under distribution shift

How much does the source of the training images matter? In a small offline experiment, a CNN trained on synthetic images matched **0 of 45** real strings. The real-only run matched **30 of 45**. Both figures require all four positions to be correct. A larger experiment also showed why the history of the test labels matters.

[Results and limitations](docs/results.md) · [Method](docs/method.md) · [Reproduction](docs/reproduction.md) · [Data and ethics](docs/ethics.md)

## What the experiments show

| Training data | Correct strings | Accuracy | 95% Wilson interval |
| --- | ---: | ---: | ---: |
| Synthetic only | 0 / 45 | 0.0% | 0.0–7.9% |
| Synthetic, then real | 3 / 45 | 6.7% | 2.3–17.9% |
| Real only, 210 training images | 30 / 45 | 66.7% | 52.1–78.6% |
| Real only, 1,050 training images, original labels | 220 / 225 | 97.8% | 94.9–99.0% |

The last row uses a different split and training schedule. It measures agreement with the original annotations. Later review included the test images, so the [post-review scores](docs/results.md#label-review) measure consistency on known data. Generalization to a fresh sample remains unmeasured.

![Training loss and validation accuracy for the two real-data experiments](docs/figures/training_curves.png)

## Design and cost

A shared convolutional encoder feeds four classification heads. This fixed-length design makes it possible to compare exact matches with position-level errors. The model has **1,146,632 trainable parameters**.

On one CPU thread, a single forward pass had a median latency of **9.23 ms** and a p95 of **11.29 ms**. Batch 8 reached 130.02 images/s versus 131.62 at batch 32, while mean batch latency rose from 61.53 to 243.12 ms. These timings exclude file decoding and preprocessing. [Recorded environment and measurements](docs/benchmark_final_cpu.json)

## Check the numbers

Run from the repository root with Python 3.10 or later. The report uses the [published counts](docs/evaluation_counts.csv) and the standard library. It needs no network access, model weights or private images.

```bash
python scripts/report_results.py
```

The study uses historical samples from a single university login CAPTCHA format. The public analysis covers offline evaluation. The private corpus and trained checkpoints are excluded. The figures contain selected examples. See the [scope and limitations](docs/ethics.md) before reusing this material.

