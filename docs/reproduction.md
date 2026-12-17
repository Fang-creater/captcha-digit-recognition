# Reproducing the published analysis

## Recalculate the table

From the root of a fresh checkout, run the following with Python 3.10 or newer.

```bash
python scripts/report_results.py
```

The command reads [evaluation_counts.csv](evaluation_counts.csv), checks that the reported counts are compatible and prints image-level accuracy and Wilson intervals. It labels the two reviewed rows separately. No external data, network connection or additional package is required for this command.

## Regenerate the three quantitative figures

The [curves](records/learning_curves.csv), [test counts](evaluation_counts.csv) and [timings](benchmark_final_cpu.json) are sufficient to regenerate the numerical figures with Python and Matplotlib. The plots use all recorded epochs without smoothing.

```bash
python -m pip install "matplotlib>=3.7"
python scripts/plot_agreement.py
```

## Record provenance

The [audit script](../scripts/audit_records.py) reads the six historical evaluation summaries, validates their rounded counts, and extracts the two pre-review learning histories. It compares resolved paths and SHA-256 file digests across the current manifests. The export contains only [counts of overlaps](records/partition_audit.json) and epoch-level aggregates. The private files are required to repeat this audit. Repository tests exercise the same logic on toy files, including identical content under different names.

## Run the checks

In a virtual environment with the project dependencies installed, run the complete suite.

```bash
python -m pytest
```

[Evidence tests](../tests/test_evidence.py) check that the report works outside the repository root, that the reviewed rows remain separate and that stored CPU throughput agrees with batch size and mean latency to rounding precision.

## Limits of reproduction

The CSV summarizes six local evaluations. The [timing report](benchmark_final_cpu.json) contains environment metadata and aggregate latencies. The original label revisions, training images, weights and individual timing samples are outside this release. The public checks can verify the arithmetic and reporting protocol. They cannot independently reconstruct predictions, certify the original labels or recover the latency distribution. File equality detects exact copies only. The audit cannot establish that similar images are independent or reconstruct older split versions.
