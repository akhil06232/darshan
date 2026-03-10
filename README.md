# ML Data Loading I/O Behavior Analysis

This project explores I/O behavior in machine learning data loading pipelines using
PyTorch DataLoader, synthetic datasets, and Darshan I/O profiling reports.

## Project Structure

```
darshan_reports/
├── README.md                    # This file
├── generate_dataset.py          # Phase 1: Synthetic dataset generator
├── benchmark_dataloader.py      # Phase 2 & 3: DataLoader implementation & benchmarking
├── extract_metrics.py           # Darshan HTML report metrics extractor
├── report.md                    # Final 2-page report
├── 1/run_1_ranks.html           # Darshan report: 1 rank
├── 2/run_2_ranks.html           # Darshan report: 2 ranks
├── 4/run_4_ranks.html           # Darshan report: 4 ranks
├── 8/run_8_ranks.html           # Darshan report: 8 ranks
└── 32/run_32_ranks.html         # Darshan report: 32 ranks
```

## Prerequisites

- Python 3.8+
- NumPy
- PyTorch (1.10+)

Install dependencies:

```bash
pip install numpy torch
```

## Phase 1: Generate Synthetic Dataset

Generate a reproducible synthetic dataset (default 5 GB):

```bash
python generate_dataset.py --output_dir ./synthetic_data --total_size_gb 5.0 --seed 42
```

**Options:**
- `--output_dir`: Directory for output files (default: `./synthetic_data`)
- `--total_size_gb`: Total size in GB, 5-10 GB range (default: `5.0`)
- `--seed`: Random seed for reproducibility (default: `42`)

Each generated `.npz` file contains:
- `data`: float32 arrays of shape `(N, 3, 64, 64)` (synthetic image data)
- `labels`: int32 arrays of shape `(N,)` with values 0-9

## Phase 2 & 3: Benchmark DataLoader

Run the DataLoader benchmark with configurable `num_workers`:

```bash
python benchmark_dataloader.py --data_dir ./synthetic_data --batch_size 64 --workers 1 2 4 8
```

**Options:**
- `--data_dir`: Path to dataset directory (default: `./synthetic_data`)
- `--batch_size`: Batch size (default: `64`)
- `--num_epochs`: Epochs per configuration (default: `3`)
- `--workers`: List of `num_workers` values to test (default: `1 2 4 8`)
- `--output`: Output JSON file path (default: `benchmark_results.json`)

**Output:**
- Console: Per-epoch timing, throughput, and summary table with scaling efficiency
- JSON: Detailed results including `scaling_efficiency = T1 / (n * Tn) * 100`

## Phase 4: Analyze Darshan Reports

Extract key I/O metrics from the provided Darshan HTML reports:

```bash
python extract_metrics.py
```

This extracts job metadata, POSIX/STDIO module statistics (bytes read/written,
I/O performance estimates, file counts) from all five rank configurations.

## Scaling Efficiency Formula

$$E = \frac{T_1}{n \times T_n} \times 100$$

Where:
- $T_1$ = average epoch time with `num_workers=1`
- $T_n$ = average epoch time with `num_workers=n`
- $E$ = scaling efficiency (100% = perfect linear scaling)
