# When 90% digit accuracy means 67% exact matches

I evaluated a four-head convolutional network on a fixed-length digit recognition task. In one experiment the model matched **162 of 180 digits**, yet it got **15 of 45 strings** partly wrong. That difference changes how I would report the performance of the system.

The [study](docs/method.md) uses historical images from one university CAPTCHA format. This repository documents offline evaluation, uncertainty and computational cost. The [scope and data policy](docs/ethics.md) explain the limits on reuse.

[Evaluation record](docs/results.md) · [Aggregate counts](docs/evaluation_counts.csv) · [CPU measurements](docs/benchmark_final_cpu.json) · [Reproduce the analysis](#reproduce-the-analysis)

## What the training data changed

The shared convolutional encoder feeds four classification heads, one per position. A prediction counts as an exact match only if **all four** agree with the original label. This makes one image the unit of analysis.

![Exact agreement and Wilson intervals. The first three runs matched 0, 3 and 30 of 45 strings. The separate larger run matched 220 of 225.](docs/figures/agreement.png)

The synthetic-only model matched **0/45** strings from the real source. Even with no matches, the upper end of the 95% Wilson interval is 7.9%. The small real-only run matched **30/45** with a wide interval of 52.1–78.6%.

The large gap raises a question about distribution shift. The runs also differ in the number of training images and epochs. These records cannot tell us how much of the difference came from image source alone. The larger experiment used a separate split, so I report it separately.

## How much can aggregate counts tell us?

On the small real-only split, the counts of correct digits by position were 41, 42, 38 and 41. The missing information is how often the errors **overlapped on the same image**.

| Question | Deduction from the saved counts |
| --- | --- |
| How many strings could be correct from the position counts alone? | At most 38, since every correct string needs a correct third digit. At least 27, since 18 errors can affect at most 18 of 45 images. |
| What does the observed 30/45 add? | The 18 errors occurred in 15 strings. After assigning one to each failed string, three errors remain. Between one and three strings had multiple errors. |
| What happened on the larger split? | There were 895 correct digits out of 900 and 220 exact matches out of 225. All five mismatched strings therefore differed in exactly one position. |

Multiplying four position accuracies assumes independent errors. The counts allow the bounds above without that assumption. The [tests](tests/test_evidence.py) check the calculation against all 4,096 possible patterns of correct and incorrect predictions on three four-position samples.

## Why I report 220/225

The larger experiment agreed with the original annotations on **97.8%** of images (95% Wilson interval 94.9–99.0%). Later, predictions informed a label review that included the test partition. Subsequent evaluations reached 224/225 and 225/225. Once test cases influenced the review, those numbers measured consistency on familiar data.

I keep the [review history](docs/results.md#label-review) visible because the highest number is the easiest to misinterpret. The original and revised label files are unavailable as a versioned pair. The evidence cannot establish exactly how many labels were wrong or predict performance on a fresh source.

## Latency and throughput answer different questions

The model has 1,146,632 trainable parameters. On one CPU thread, a single-image forward pass took **9.23 ms at the median** and **11.29 ms at p95**. Increasing the batch from 8 to 32 raised throughput by only 1.2% while mean time per batch rose from 61.53 to 243.12 ms.

The [timing record](docs/results.md#cpu-timing) covers 100 measured passes per setting on preallocated inputs. It excludes file decoding, preprocessing and queueing. These are model timings. End-to-end latency remains unmeasured.

## Reproduce the analysis

The first command uses Python 3.10+ and the standard library. The optional second command rebuilds the figure with Matplotlib. Both read only the public CSV.

```bash
python scripts/report_results.py
python scripts/plot_agreement.py
```

The counts were reconstructed from saved metrics. The private corpus, individual label files and trained checkpoints are excluded. The [reproduction notes](docs/reproduction.md) describe what can be checked independently. The follow-up statistical analysis, tests and documentation used AI assistance.

