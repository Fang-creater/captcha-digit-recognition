# Evaluation record

[Overview](../README.md) · [Counts](evaluation_counts.csv) · [CPU measurements](benchmark_final_cpu.json)

## Historical evaluations

The unit of evaluation is one image. Exact match requires four correct positions. The numerator in each position column counts correct predictions over the same images. The counts are reconstructed by multiplying the saved accuracy by the image count and rounding to the nearest integer.

| Run | Exact | Position 1 | Position 2 | Position 3 | Position 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Synthetic only | 0/45 | 6 | 20 | 20 | 28 |
| Synthetic, then real | 3/45 | 25 | 25 | 29 | 31 |
| Real, small set | 30/45 | 41 | 42 | 38 | 41 |
| Real, larger set before review | 220/225 | 224 | 225 | 224 | 222 |

Five strings disagreed with the original annotations in the larger experiment. The four position counts sum to 895 correct digits out of 900. Reporting only the digit rate would hide the difference between 99.4% digit agreement and 97.8% exact agreement.

The training schedules differ. The synthetic run used 3,000 training samples over 8 epochs. Adaptation used 210 real training images over 30 epochs. The small real-only run used 210 images over 80 epochs. The larger run used 1,050 over 60 epochs. These comparisons cannot isolate the effect of sample count or pretraining.

## Label review

Predictions on the 1,500-image collection informed a review that included the test partition. The saved reports show 224/225 after a 15-epoch follow-up and 225/225 after a further 12 epochs. These numbers describe consistency with reviewed labels. They cannot estimate accuracy on new images.

Historical notes disagree about the number of edits. The original and corrected label manifests are unavailable as a versioned pair, so no exact correction count is claimed. To obtain an independent estimate, a separate, authorized dataset would need independently prepared labels, duplicate checks, and a fixed evaluation protocol decided before viewing predictions.

## Uncertainty

The [report script](../scripts/report_results.py) calculates two-sided 95% Wilson intervals from exact matches, treating images as independent Bernoulli trials. The intervals describe sampling uncertainty conditional on the recorded annotations. They do not cover label errors, related samples, selection bias or shifts in the generating process.

## CPU timing

The recorded run used one PyTorch thread, 20 warm-ups and 100 timed forward passes per batch size on preallocated random inputs. The model was in evaluation mode. The checkpoint was 4,609,838 bytes. Wall-clock timings exclude image decoding, preprocessing and queueing.

| Batch | Mean (ms/batch) | p50 | p95 | Images/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 9.447 | 9.231 | 11.292 | 105.85 |
| 8 | 61.531 | 60.988 | 65.930 | 130.02 |
| 16 | 128.254 | 124.293 | 155.375 | 124.75 |
| 32 | 243.121 | 241.691 | 253.858 | 131.62 |

Throughput equals 1,000 times batch size divided by mean latency in milliseconds. The dip at batch 16 and the small difference between 8 and 32 warrant repeated runs before choosing a batch size. No mobile performance result was recorded.
