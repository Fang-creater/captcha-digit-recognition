# Four-Digit Recognition under Distribution Shift

**An offline study of sequence accuracy, annotation quality and inference cost**

I evaluated a convolutional classifier on two annotated collections of 300 and 1,500 images from one CAPTCHA format. I measured exact agreement across all four positions, compared synthetic and real training data, and examined how annotation review affected the interpretation of the results. On the larger test partition the model matched **220 of 225 original labels (97.8%)**. The 95% Wilson interval was **94.9–99.0%**.

![Test agreement for the four historical experiments, with image-level Wilson intervals.](docs/figures/agreement.png)

*Figure 1. Exact agreement with the original labels. The first three experiments each used 45 test images. The fourth used a separate 225-image test partition and a different training schedule.*

[Study design](docs/method.md) · [Evaluation record](docs/results.md) · [Learning curves](docs/records/learning_curves.csv) · [Partition audit](docs/records/partition_audit.json) · [Reproduction](docs/reproduction.md)

## 1. Data and evaluation protocol

My primary outcome was the proportion of images for which every predicted digit agreed with its annotation. A single error changes the result for the entire image. I retained the four position-level counts as secondary measures to examine how errors were distributed.

| Collection | Training | Validation | Test | First epoch attaining peak validation agreement | Peak validation | Test agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 300 images | 210 | 45 | 45 | 65 of 80 | 31/45 | 30/45 |
| 1,500 images | 1,050 | 225 | 225 | 35 of 60 | 222/225 | 220/225 |

For the larger collection, a [partition audit](scripts/audit_records.py) compared file paths and SHA-256 digests across the three current manifests. The audit found **1,500 distinct file contents** and no byte-identical files shared between partitions. This check cannot exclude near-duplicates or establish that the 300-image and 1,500-image collections are independent.

## 2. Model and learning dynamics

I used a shared convolutional encoder with one ten-class output per position. This design exploits the fixed length of the labels. Sharing the feature representation also allows the four predictions to depend on common visual evidence, so independence between position errors cannot be assumed.

![Original model diagram showing a shared image encoder and four position-specific outputs.](docs/figures/architecture.png)

*Figure 2. Model architecture. The four outputs share the same image representation. The recorded network contains 1,146,632 trainable parameters.*

I used summed cross-entropy for optimization and complete-string agreement on the validation partition for model selection. Recording both measures exposed a difference between continued loss reduction and the discrete changes in the number of correctly classified images.

![Training loss and exact validation agreement over 80 epochs and 60 epochs for the two annotated collections.](docs/figures/validation.png)

*Figure 3. The 140 recorded epochs, without smoothing. Endpoint labels show the final validation observations. The larger collection reached its peak of 222/225 earlier in training and ended at 221/225. [Original training plot](docs/figures/training_curves.png) · [Epoch records](docs/records/learning_curves.csv)*

## 3. Transfer and error analysis

On the small test partition, the synthetic-only run matched 0/45 strings. The run with subsequent adaptation matched 3/45 and the real-only run matched 30/45. The poor transfer is consistent with a mismatch between the two image sources. The schedules also differed in duration, so these observations do not isolate a causal effect of pretraining.

| Evaluation | Correct digits | Digit agreement | Exact strings | Exact agreement |
| --- | ---: | ---: | ---: | ---: |
| Synthetic only | 74/180 | 41.1% | 0/45 | 0.0% |
| Synthetic followed by real data | 110/180 | 61.1% | 3/45 | 6.7% |
| Real data, smaller collection | 162/180 | 90.0% | 30/45 | 66.7% |
| Real data, larger collection | 895/900 | 99.4% | 220/225 | 97.8% |

The smaller real-only run illustrates the limitation of digit accuracy. The four position counts were 41, 42, 38 and 41. At most 38 strings could agree in full because only 38 agreed in the third position. At least 27 strings must agree in full because 18 errors can affect at most 18 of 45 images. The observed count of 30 places 18 errors in 15 images, so **between one and three images had multiple errors**.

In the larger test partition, five digit errors were distributed over exactly five mismatched strings. Each mismatch therefore involved a single position. This result follows from the [aggregate counts](docs/evaluation_counts.csv) without reconstructing individual predictions. The [statistical tests](tests/test_evidence.py) check the bounds against all 4,096 possible agreement patterns for three four-position samples.

### Annotation review and validity

The subsequent label review included test images and used information from model predictions. Follow-up runs recorded 224/225 and 225/225 matches in the [review history](docs/results.md#label-review). I treat these values as measures of consistency with revised annotations. The original 220/225 result is the primary estimate because it precedes that review.

The intervals in Figure 1 describe sampling uncertainty under the assumption of independent images. They do not incorporate label errors or dependence between images from the same source. Performance on a new source remains unmeasured.

## 4. Computational evaluation

I measured the cost of a forward pass separately from the statistical evaluation. At batch size one, the recorded median was **9.23 ms** and the 95th percentile was **11.29 ms**. Increasing the batch from 8 to 32 raised throughput by 1.2%, while mean batch latency increased from 61.53 to 243.12 ms. The small throughput difference provides limited justification for the longer batch latency in this measurement.

![CPU batch latency and throughput at batch sizes one, eight, sixteen and thirty-two.](docs/figures/latency.png)

*Figure 4. Single-thread CPU measurements with preallocated inputs. Each setting includes 20 warm-up passes and 100 measured passes. The [timing record](docs/benchmark_final_cpu.json) excludes image decoding, preprocessing and queueing.*

## 5. Reproducibility and scope

The first command recalculates exact agreement, confidence intervals and error bounds from the public counts using the Python standard library. The second regenerates Figures 1, 3 and 4 with Matplotlib. Both operate on aggregate files.

```bash
python scripts/report_results.py
python scripts/plot_agreement.py
```

The [reproduction notes](docs/reproduction.md) distinguish checks on the published records from the local audit of six evaluations and two learning histories. The [test suite](tests/) includes checks for file overlap, sample counts, epoch coverage and throughput calculations.

The historical images came from one university login format. The release is limited to offline study. The private collections, per-image manifests and trained checkpoints are excluded. See [data handling and permitted use](docs/ethics.md). The subsequent statistical analysis, audit tooling, tests and documentation were developed with AI assistance.

