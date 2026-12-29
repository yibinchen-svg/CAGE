"""Object-size statistics of a patched dataset, cached next to the samples."""

import os

import numpy as np
from tqdm import tqdm

STATS_FILENAME = "data_distribution.npy"


def list_samples(data_root):
    """Names of the ``.npz`` samples stored in ``data_root``."""
    return [name for name in os.listdir(data_root) if name.endswith(".npz")]


def _as_sequence(value):
    """Iterate over the per-frame target dicts stored in an ``.npz`` entry."""
    if isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype == object:
        value = value.item()
    if isinstance(value, dict):
        return list(value.values())
    return list(value)


def load_or_compute_stats(data_root):
    """Return ``{'size_mean', 'size_std', 'file_list'}`` for a dataset root.

    The cache is recomputed when it is missing or when it was written by an
    earlier version of the pipeline that stored 3D sizes.
    """
    stats_path = os.path.join(data_root, STATS_FILENAME)
    if os.path.exists(stats_path):
        try:
            stats = np.load(stats_path, allow_pickle=True).item()
            if "size_mean" in stats and np.array(stats["size_mean"]).shape == (2,):
                if not isinstance(stats.get("file_list"), (list, tuple)):
                    stats["file_list"] = list_samples(data_root)
                return stats
        except Exception:
            pass

    print(f"Statistics file '{stats_path}' is missing or outdated, recomputing...")
    sizes = []
    samples = list_samples(data_root)
    for filename in tqdm(samples, desc="Dataset statistics"):
        try:
            with np.load(os.path.join(data_root, filename), allow_pickle=True) as data:
                if "target_infos" not in data:
                    continue
                for target in _as_sequence(data["target_infos"]):
                    if target is None or "size" not in target:
                        continue
                    size_2d = np.array(target["size"], dtype=np.float32).ravel()[:2]
                    if size_2d.shape == (2,):
                        sizes.append(size_2d)
        except Exception:
            continue

    if not sizes:
        raise ValueError(f"No valid 'size' entries found in '{data_root}'.")

    size_array = np.array(sizes, dtype=np.float32)
    stats = {
        "size_mean": np.mean(size_array, axis=0),
        "size_std": np.std(size_array, axis=0),
        "file_list": samples,
    }
    np.save(stats_path, stats)
    return stats
