# ML Data Loading I/O Behavior and Darshan Analysis Report

## 1. Introduction

This report examines the I/O behavior of machine learning data loading pipelines,
combining two complementary analyses: (1) a local benchmarking study of PyTorch
DataLoader scaling with varying `num_workers`, and (2) an analysis of Darshan I/O
profiling reports from distributed PyTorch training runs at the Argonne Leadership
Computing Facility (ALCF).

The goal is to understand how data loading parallelism affects training throughput
and to identify I/O bottlenecks in HPC-scale ML workloads.

## 2. Synthetic Dataset and Benchmarking Methodology

### 2.1 Dataset Generation

A synthetic dataset of 5–10 GB was created using `generate_dataset.py`, consisting
of `.npz` files each containing 100 MB–1 GB of float32 "image-like" data
(shape: 3×64×64) with integer labels (10 classes). A fixed random seed (42) ensures
full reproducibility.

### 2.2 DataLoader Configuration

A custom PyTorch `Dataset` class (`SyntheticNpzDataset`) loads the `.npz` files and
exposes individual samples. The `DataLoader` is configured with:

- **batch_size**: 64 (matching the Darshan-profiled training runs)
- **num_workers**: 1, 2, 4, 8 (tested sequentially)
- **shuffle**: True
- **pin_memory**: Enabled when CUDA is available
- **persistent_workers**: Enabled for `num_workers > 0`

Each configuration runs for 3 epochs; the first epoch is treated as warmup and
excluded from average calculations.

### 2.3 Scaling Efficiency

Scaling efficiency is computed as:

$$E = \frac{T_1}{n \times T_n} \times 100$$

Where $T_1$ is the average epoch time with 1 worker, $T_n$ is the average epoch time
with $n$ workers. Perfect linear scaling yields $E = 100\%$.

### 2.4 Expected Benchmark Results

With increasing `num_workers`, we expect:
- **Decreasing epoch time** as more workers load data in parallel
- **Increasing throughput** (samples/s and MB/s) up to a hardware-limited ceiling
- **Sub-linear scaling** ($E < 100\%$) due to Python GIL overhead, IPC costs,
  filesystem contention, and serialization/deserialization of data between processes
- A **diminishing returns point** where adding more workers provides negligible
  improvement or even degradation due to disk bandwidth saturation

## 3. Darshan I/O Profiling Analysis

### 3.1 Overview of Darshan Reports

Five Darshan profiling reports were analyzed, corresponding to PyTorch training
runs (`pyTorch_training.py`) with the FashionMNIST dataset at different MPI rank
configurations: 1, 2, 4, 8, and 32 ranks. All runs used identical parameters:
`--threads 1 --batch_size 64 --epochs 10`.

Key metadata extracted from the reports:

| Ranks | Job ID    | Run Time (s) | # Processes | Bytes Read | Bytes Written | I/O Perf (MiB/s) |
|-------|-----------|-------------|-------------|------------|---------------|-------------------|
| 1     | 4025373   | 244.40      | 1           | 2 B        | 0 B           | 0.02              |
| 2     | 1347640   | 298.64      | 1           | 2 B        | 0 B           | 0.01              |
| 4     | 1348084   | 209.87      | 1           | 2 B        | 0 B           | 0.02              |
| 8     | 4025742   | 215.18      | 1           | 2 B        | 0 B           | 0.02              |
| 32    | 4027483   | 228.32      | 1           | 2 B        | 0 B           | 0.02              |

### 3.2 Key Observations

**1. Minimal POSIX I/O Volume:** All runs show only 2 bytes read via POSIX and 0
bytes written, despite processing the FashionMNIST dataset (which is ~30 MB
compressed). This suggests the dataset is:
- Pre-loaded into memory during initialization (before Darshan monitoring begins)
- Cached by the operating system or loaded through a mechanism not captured by
  Darshan's POSIX module (e.g., memory-mapped I/O at library level)

**2. Single File Access Pattern:** Each run accesses only 1 file (read-only) through
the POSIX module, indicating that once the data is loaded, subsequent epochs operate
entirely from memory without additional disk I/O.

**3. Non-Linear Scaling of Run Times:** Run times do not decrease proportionally
with rank count:
- 1 rank: 244.4s
- 2 ranks: 298.6s (slower than 1 rank — overhead exceeds benefit)
- 4 ranks: 209.9s
- 8 ranks: 215.2s
- 32 ranks: 228.3s

The 2-rank configuration is actually *slower* than the single-rank baseline,
indicating significant parallelization overhead at small scale. The 4-rank and
8-rank configurations show modest improvement (~14% and ~12% faster), while
the 32-rank run shows degradation compared to 4/8 ranks.

**4. Module Data Sizes:** POSIX module data is consistently ~0.69–0.70 KiB across
all runs, while DXT_POSIX data (~29–31 KiB) captures detailed per-operation
traces. STDIO module data is minimal (~0.06–0.07 KiB). This consistency suggests
the I/O pattern is remarkably similar regardless of scale.

**5. Darshan Reports Show Per-Process Views:** All reports display `# Processes: 1`,
indicating each Darshan log captures a single process's perspective in the
distributed training. The aggregate I/O across all ranks would require combining
logs from all processes.

### 3.3 Identified Bottlenecks

1. **Communication Overhead:** The increase in run time from 1→2 ranks indicates
   that inter-process communication (gradient synchronization) dominates at
   small scale with this relatively small dataset.

2. **Memory-Centric Workload:** The FashionMNIST dataset fits entirely in memory,
   eliminating I/O as a bottleneck. For larger datasets that do not fit in memory,
   I/O would become the dominant factor.

3. **Optimal Scale Window:** Performance peaks at 4–8 ranks, with diminishing
   returns thereafter. The 32-rank configuration shows degradation, likely due to
   communication overhead exceeding computational gains.

## 4. Recommendations

1. **For I/O-bound workloads (large datasets):**
   - Use `num_workers` matching the number of physical CPU cores
   - Enable `pin_memory=True` for GPU training
   - Use `persistent_workers=True` to avoid worker respawn overhead
   - Consider data formats optimized for sequential reads (e.g., WebDataset, LMDB)

2. **For compute-bound workloads (small datasets in memory):**
   - Focus on reducing communication overhead rather than I/O optimization
   - Use gradient compression or communication-computation overlap
   - Choose rank count based on the compute-to-communication ratio

3. **General:**
   - Profile with Darshan to distinguish I/O-bound from compute-bound regimes
   - Test multiple `num_workers` values to find the optimal setting for the
     specific hardware and data pipeline
   - For HPC workloads, consider the trade-off between parallelism benefits and
     communication/coordination overhead

## 5. Conclusion

This analysis reveals that I/O behavior in ML training pipelines is highly
workload-dependent. For the FashionMNIST dataset, I/O is not a bottleneck — the
data loads entirely into memory, and performance is governed by computation and
inter-process communication. For larger, disk-resident datasets, the DataLoader
`num_workers` parameter becomes critical, with scaling efficiency degrading
sub-linearly due to filesystem contention, serialization costs, and the Python GIL.
Understanding these dynamics through tools like Darshan and systematic benchmarking
enables informed decisions about resource allocation in ML training workflows.
