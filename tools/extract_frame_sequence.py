"""Dump a short camera sequence that starts from one sample_data_token."""

import argparse
import os

import cv2
from nuscenes.nuscenes import NuScenes

from src.common.config import load_config

START_SDT = '0fa349e7fbdd406cae17a1b1e19966ae'
SAVE_DIR = './extracted_sequences'


def save_sampled_sequence(nusc, start_sdt, output_dir, num_images=9, step=2):
    """Save num_images frames from start_sdt, keeping one frame every step frames."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created directory: {output_dir}")

    current_sdt = start_sdt
    extracted_count = 0

    print(f"Starting extraction from SDT: {start_sdt}")

    while current_sdt and extracted_count < num_images:
        sd_record = nusc.get('sample_data', current_sdt)
        img_path = os.path.join(nusc.dataroot, sd_record['filename'])

        img = cv2.imread(img_path)
        if img is not None:
            name = f"frame_{extracted_count + 1:02d}_{current_sdt}.jpg"
            save_path = os.path.join(output_dir, name)
            cv2.imwrite(save_path, img)
            print(f"Saved [{extracted_count + 1}/{num_images}]: {save_path}")
            extracted_count += 1
        else:
            print(f"Failed to read image: {img_path}")
            break

        # step=2 follows next twice, so one frame is skipped between two saved frames.
        temp_sdt = current_sdt
        for _ in range(step):
            temp_sd_record = nusc.get('sample_data', temp_sdt)
            temp_sdt = temp_sd_record['next']
            if not temp_sdt:
                break

        current_sdt = temp_sdt

    print(f"\nFinished. Extracted {extracted_count} images.")


if __name__ == '__main__':
    config = load_config()

    parser = argparse.ArgumentParser()
    parser.add_argument('--start-token', default=START_SDT)
    parser.add_argument('--output-dir', default=SAVE_DIR)
    parser.add_argument('--num-images', type=int, default=9)
    parser.add_argument('--step', type=int, default=2)
    args = parser.parse_args()

    nusc = NuScenes(version=config.dataset.version, dataroot=config.dataset.root, verbose=False)

    save_sampled_sequence(
        nusc,
        start_sdt=args.start_token,
        output_dir=args.output_dir,
        num_images=args.num_images,
        step=args.step,
    )
