"""Random slideshow over the images of one visualisation directory."""

import argparse
import os
import random

import matplotlib
matplotlib.use('TkAgg')  # must be set before importing pyplot

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

from src.common.config import load_config

NUM_FILES_TO_SHOW = 50
DELAY_SECONDS = 3


def run_slideshow(directory_path, num_files=NUM_FILES_TO_SHOW, delay_seconds=DELAY_SECONDS):
    """Show randomly picked images one after another, each for a fixed time."""
    print("--- Slideshow mode ---")
    print(f"Target directory: {directory_path}")

    if not os.path.isdir(directory_path):
        print(f"Error: directory does not exist -> '{directory_path}'")
        return

    try:
        all_images = [
            f for f in os.listdir(directory_path)
            if os.path.isfile(os.path.join(directory_path, f))
            and f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]
        if not all_images:
            print("Error: no image files were found in this directory.")
            return
        print(f"Found {len(all_images)} image files in the directory.")
    except Exception as e:
        print(f"Error while reading the directory: {e}")
        return

    num_to_show = min(num_files, len(all_images))
    random.shuffle(all_images)
    files_to_show = all_images[:num_to_show]

    print(f"\nShowing {len(files_to_show)} of them, {delay_seconds} seconds each...")
    print("-" * 20)

    # A single figure is reused for every image, so the window does not pile up.
    fig, ax = plt.subplots(figsize=(12, 7))

    plt.ion()
    plt.show()

    for i, filename in enumerate(files_to_show):
        full_path = os.path.join(directory_path, filename)

        try:
            print(f"Showing ({i + 1}/{len(files_to_show)}): {filename}")
            img = mpimg.imread(full_path)

            ax.clear()
            ax.imshow(img)
            ax.set_title(f"({i + 1}/{len(files_to_show)}) {filename}")
            ax.axis('off')

            fig.canvas.draw()
            fig.canvas.flush_events()

            # plt.pause waits while keeping the GUI event loop alive, unlike time.sleep.
            plt.pause(delay_seconds)

        except Exception as e:
            print(f"Error while processing file {filename}: {e}")

    plt.ioff()
    plt.close(fig)
    print("--- Slideshow finished ---")


if __name__ == '__main__':
    config = load_config()

    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', default=config.paths.visual_seg_root)
    parser.add_argument('--num-files', type=int, default=NUM_FILES_TO_SHOW)
    parser.add_argument('--delay-seconds', type=float, default=DELAY_SECONDS)
    args = parser.parse_args()

    run_slideshow(args.directory, num_files=args.num_files, delay_seconds=args.delay_seconds)
