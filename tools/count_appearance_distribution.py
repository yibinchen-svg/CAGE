"""Count the appearance indices stored in the last two fields of the sample names."""

import argparse
import os
from collections import Counter

from src.common.config import load_config


def count_final_parts(folder_paths):
    """Tally the two trailing numbers of every ``.npz`` name, per folder."""
    results = {}

    for folder in folder_paths:
        last_part_counts = Counter()
        second_last_part_counts = Counter()

        if not os.path.isdir(folder):
            print(f"Warning: {folder} is not a valid directory. Skipped.")
            continue

        for filename in os.listdir(folder):
            if not filename.endswith('.npz'):
                continue

            parts = filename.split('_')
            if len(parts) < 5:
                continue

            try:
                second_last = int(parts[-2])
                last = int(parts[-1].split('.')[0])
                if 0 <= second_last <= 9:
                    second_last_part_counts[second_last] += 1
                if 0 <= last <= 9:
                    last_part_counts[last] += 1
            except ValueError:
                continue

        last_counts_list = [last_part_counts[i] for i in range(10)]
        second_last_counts_list = [second_last_part_counts[i] for i in range(10)]

        results[folder] = {
            'second_last': second_last_counts_list,
            'last': last_counts_list
        }

    for folder, counts in results.items():
        print(f"Folder: {folder}")
        print("  Second Last Number Distribution (Index 0-9):", counts['second_last'])
        print("  Last Number Distribution (Index 0-9):", counts['last'])


if __name__ == '__main__':
    config = load_config()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--folders',
        nargs='+',
        default=[config.paths.boston_dataset_root, config.paths.singapore_dataset_root],
    )
    args = parser.parse_args()

    count_final_parts(args.folders)
