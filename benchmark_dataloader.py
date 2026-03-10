"""
Phase 2 & 3: PyTorch Dataset/DataLoader Implementation and Benchmarking

Implements a custom PyTorch Dataset that loads synthetic .npz files,
and benchmarks DataLoader performance with different num_workers settings.

Measures:
  - Epoch time
  - Throughput (samples/second and MB/s)
  - Scaling efficiency: E = T1 / (n * Tn) * 100
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import glob
import time
import argparse
import json


class SyntheticNpyDataset(Dataset):
    """
    PyTorch Dataset that loads synthetic data from .npy files.

    Each chunk consists of:
      - data_XXXX.npy: float32 array of shape (N, 3, 64, 64)
      - labels_XXXX.npy: int32 array of shape (N,)

    Files are opened with memory mapping (mmap_mode='r') for
    memory-efficient random access without loading entire arrays.
    """

    def __init__(self, data_dir):
        """
        Args:
            data_dir: Path to directory containing .npy data files.
        """
        self.data_dir = data_dir
        self.data_files = sorted(glob.glob(os.path.join(data_dir, "data_*.npy")))
        if not self.data_files:
            raise FileNotFoundError(f"No data_*.npy files found in {data_dir}")

        self.label_files = [
            f.replace("data_", "labels_") for f in self.data_files
        ]

        # Build index: map global sample index -> (file_index, local_index)
        # Use mmap to get shapes without loading data into memory
        self.index_map = []
        self.file_sample_counts = []
        total_samples = 0

        for fpath in self.label_files:
            labels = np.load(fpath, mmap_mode='r')
            n = len(labels)
            self.file_sample_counts.append(n)
            for local_idx in range(n):
                self.index_map.append((len(self.file_sample_counts) - 1, local_idx))
            total_samples += n

        self.total_samples = total_samples
        # Per-worker mmap cache (lightweight, OS-managed)
        self._mmap_cache = {}

        print(f"Dataset initialized: {len(self.data_files)} chunks, "
              f"{self.total_samples} total samples")

    def __len__(self):
        return self.total_samples

    def _get_mmap(self, file_idx):
        """Get or open a memory-mapped reference to a data/label file."""
        if file_idx not in self._mmap_cache:
            self._mmap_cache[file_idx] = (
                np.load(self.data_files[file_idx], mmap_mode='r'),
                np.load(self.label_files[file_idx], mmap_mode='r'),
            )
        return self._mmap_cache[file_idx]

    def __getitem__(self, idx):
        file_idx, local_idx = self.index_map[idx]
        data_mmap, label_mmap = self._get_mmap(file_idx)

        data = torch.from_numpy(data_mmap[local_idx].copy())
        label = int(label_mmap[local_idx])

        return data, label


def benchmark_dataloader(data_dir, num_workers, batch_size=64, num_epochs=3):
    """
    Benchmark DataLoader with given num_workers.

    Args:
        data_dir: Path to dataset directory.
        num_workers: Number of DataLoader worker processes.
        batch_size: Batch size (default: 64).
        num_epochs: Number of epochs to run (default: 3).

    Returns:
        dict with benchmark results.
    """
    dataset = SyntheticNpyDataset(data_dir)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )

    total_samples = len(dataset)
    # Estimate total data size
    sample_bytes = 3 * 64 * 64 * 4  # float32
    total_data_mb = total_samples * sample_bytes / (1024 ** 2)

    epoch_times = []
    print(f"\nBenchmarking: num_workers={num_workers}, "
          f"batch_size={batch_size}, epochs={num_epochs}")
    print(f"  Total samples: {total_samples}, "
          f"Data size: {total_data_mb:.1f} MB")

    for epoch in range(num_epochs):
        batch_count = 0
        epoch_start = time.time()

        for batch_data, batch_labels in loader:
            # Simulate minimal processing (just accessing the data)
            _ = batch_data.shape
            batch_count += 1

        epoch_time = time.time() - epoch_start
        epoch_times.append(epoch_time)
        throughput_samples = total_samples / epoch_time
        throughput_mb = total_data_mb / epoch_time

        print(f"  Epoch {epoch + 1}/{num_epochs}: "
              f"{epoch_time:.2f}s, "
              f"{throughput_samples:.0f} samples/s, "
              f"{throughput_mb:.1f} MB/s, "
              f"{batch_count} batches")

    # Use the average of all epochs (or exclude first for warmup)
    if num_epochs > 1:
        avg_time = np.mean(epoch_times[1:])  # Exclude warmup epoch
    else:
        avg_time = epoch_times[0]

    results = {
        "num_workers": num_workers,
        "batch_size": batch_size,
        "num_epochs": num_epochs,
        "total_samples": total_samples,
        "total_data_mb": round(total_data_mb, 2),
        "epoch_times": [round(t, 4) for t in epoch_times],
        "avg_epoch_time": round(avg_time, 4),
        "avg_throughput_samples_per_s": round(total_samples / avg_time, 2),
        "avg_throughput_mb_per_s": round(total_data_mb / avg_time, 2),
    }

    print(f"  Average (excl. warmup): {avg_time:.2f}s, "
          f"{total_samples / avg_time:.0f} samples/s, "
          f"{total_data_mb / avg_time:.1f} MB/s")

    return results


def compute_scaling_efficiency(results_list):
    """
    Compute scaling efficiency: E = T1 / (n * Tn) * 100

    Args:
        results_list: List of benchmark result dicts.

    Returns:
        List of dicts with scaling efficiency added.
    """
    # Find baseline (num_workers=1)
    baseline = None
    for r in results_list:
        if r["num_workers"] == 1:
            baseline = r
            break

    if baseline is None:
        print("Warning: No baseline (num_workers=1) found for scaling efficiency.")
        return results_list

    t1 = baseline["avg_epoch_time"]

    for r in results_list:
        n = r["num_workers"]
        tn = r["avg_epoch_time"]
        if n > 0 and tn > 0:
            efficiency = (t1 / (n * tn)) * 100
        else:
            efficiency = 0.0
        r["scaling_efficiency"] = round(efficiency, 2)

    return results_list


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark PyTorch DataLoader with varying num_workers"
    )
    parser.add_argument("--data_dir", type=str, default="./synthetic_data",
                        help="Path to synthetic dataset directory")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size (default: 64)")
    parser.add_argument("--num_epochs", type=int, default=3,
                        help="Number of epochs per configuration (default: 3)")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8],
                        help="List of num_workers to benchmark (default: 1 2 4 8)")
    parser.add_argument("--output", type=str, default="benchmark_results.json",
                        help="Output JSON file for results")
    args = parser.parse_args()

    print("=" * 70)
    print("PyTorch DataLoader Benchmark")
    print("=" * 70)
    print(f"Data directory: {args.data_dir}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs per config: {args.num_epochs}")
    print(f"Worker configs: {args.workers}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    all_results = []

    for nw in args.workers:
        result = benchmark_dataloader(
            args.data_dir,
            num_workers=nw,
            batch_size=args.batch_size,
            num_epochs=args.num_epochs,
        )
        all_results.append(result)

    # Compute scaling efficiency
    all_results = compute_scaling_efficiency(all_results)

    # Print summary table
    print("\n" + "=" * 70)
    print("BENCHMARK SUMMARY")
    print("=" * 70)
    print(f"{'Workers':>8} {'Avg Time (s)':>14} {'Samples/s':>12} "
          f"{'MB/s':>10} {'Efficiency':>12}")
    print("-" * 70)

    for r in all_results:
        eff = r.get("scaling_efficiency", "N/A")
        eff_str = f"{eff:.1f}%" if isinstance(eff, float) else eff
        print(f"{r['num_workers']:>8} {r['avg_epoch_time']:>14.2f} "
              f"{r['avg_throughput_samples_per_s']:>12.0f} "
              f"{r['avg_throughput_mb_per_s']:>10.1f} "
              f"{eff_str:>12}")

    # Save results
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
