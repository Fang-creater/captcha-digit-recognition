# Reproducing the published analysis

## Recalculate the table

From the root of a fresh checkout, run the following with Python 3.10 or newer.

```bash
python scripts/report_results.py
```

The command reads [evaluation_counts.csv](evaluation_counts.csv), checks that the reported counts are compatible and prints image-level accuracy and Wilson intervals. It labels the two reviewed rows separately. No external data, network connection or additional package is required for this command.

## Run the checks

In a virtual environment with the project dependencies installed, run:

```bash
python -m pytest
```

[Evidence tests](../tests/test_evidence.py) check that the report works outside the repository root, that the reviewed rows remain separate and that stored CPU throughput agrees with batch size and mean latency to rounding precision.

## Limits of reproduction

The CSV summarizes six local evaluations. The [timing report](benchmark_final_cpu.json) contains environment metadata and aggregate latencies. The original label revisions, training images, weights and individual timing samples are outside this release. The public checks can verify the arithmetic and reporting protocol. They cannot independently reconstruct predictions, certify the original labels or recover the latency distribution.
