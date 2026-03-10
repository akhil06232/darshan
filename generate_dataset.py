"""
Phase 1: Synthetic Dataset Generator

Generates a synthetic dataset of 5-10 GB total size, with individual files
ranging from 100 MB to 1 GB. Uses a fixed random seed for reproducibility.

Each file contains synthetic "image-like" data (random float32 tensors)
and corresponding integer labels, simulating a classification dataset.
Files are saved as .npy (uncompressed) to support memory-mapped access.
"""

import numpy as np
import os
import argparse
import time


def generate_dataset(output_dir, total_size_gb=5.0, seed=42):
    """
    Generate a synthetic dataset with reproducible random data.

    Args:
        output_dir: Directory to store generated .npy files.
        total_size_gb: Target total dataset size in GB.
        seed: Random seed for reproducibility.
    """
    np.random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    total_size_bytes = int(total_size_gb * 1024 ** 3)
    generated_bytes = 0
    file_index = 0

    # Image-like samples: 3x64x64 float32 = 49152 bytes per sample
    sample_shape = (3, 64, 64)
    bytes_per_sample = int(np.prod(sample_shape)) * 4  # float32 data only
    num_classes = 10

    print(f"Generating synthetic dataset in: {output_dir}")
    print(f"Target total size: {total_size_gb:.1f} GB")
    print(f"Sample shape: {sample_shape}, bytes per sample: {bytes_per_sample}")
    print()

    start_time = time.time()

    while generated_bytes < total_size_bytes:
        # Determine file size: random between 100 MB and 1 GB
        remaining = total_size_bytes - generated_bytes
        min_file_size = min(100 * 1024 ** 2, remaining)  # 100 MB or remaining
        max_file_size = min(1024 ** 3, remaining)  # 1 GB or remaining

        if max_file_size < min_file_size:
            file_size = max_file_size
        else:
            file_size = np.random.randint(min_file_size, max_file_size + 1)

        # Calculate number of samples for this file
        num_samples = max(1, file_size // bytes_per_sample)

        # Generate data
        data = np.random.randn(num_samples, *sample_shape).astype(np.float32)
        labels = np.random.randint(0, num_classes, size=num_samples).astype(np.int32)

        # Save as .npy files (supports memory-mapped access)
        data_path = os.path.join(output_dir, f"data_{file_index:04d}.npy")
        labels_path = os.path.join(output_dir, f"labels_{file_index:04d}.npy")
        np.save(data_path, data)
        np.save(labels_path, labels)

        data_size = os.path.getsize(data_path)
        labels_size = os.path.getsize(labels_path)
        actual_size = data_size + labels_size
        generated_bytes += actual_size
        file_index += 1

        print(f"  Chunk {file_index}: {data_path} "
              f"({data_size / (1024**2):.1f} MB, {num_samples} samples)")

    elapsed = time.time() - start_time

    print()
    print(f"Dataset generation complete!")
    print(f"  Total chunks: {file_index}")
    print(f"  Total size: {generated_bytes / (1024**3):.2f} GB")
    print(f"  Time elapsed: {elapsed:.1f} s")
    print(f"  Write throughput: {generated_bytes / (1024**2) / elapsed:.1f} MB/s")

    # Write a metadata file
    meta_path = os.path.join(output_dir, "metadata.txt")
    with open(meta_path, "w") as f:
        f.write(f"seed={seed}\n")
        f.write(f"total_chunks={file_index}\n")
        f.write(f"total_size_bytes={generated_bytes}\n")
        f.write(f"sample_shape={sample_shape}\n")
        f.write(f"num_classes={num_classes}\n")
        f.write(f"generation_time_s={elapsed:.2f}\n")

    print(f"  Metadata written to: {meta_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic dataset")
    parser.add_argument("--output_dir", type=str, default="./synthetic_data",
                        help="Output directory for dataset files")
    parser.add_argument("--total_size_gb", type=float, default=5.0,
                        help="Total dataset size in GB (default: 5.0)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    args = parser.parse_args()

    generate_dataset(args.output_dir, args.total_size_gb, args.seed)
