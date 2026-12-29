"""Show the camera image behind a single sample_data_token."""

import argparse
import os
import sys

import matplotlib.pyplot as plt
from nuscenes.nuscenes import NuScenes
from PIL import Image

from src.common.config import load_config

TOKEN_TO_VIEW = '82edaf9791024f039a3fe91235342db8'


def display_image_from_token(nusc, sample_data_token):
    """Load and display the camera image a sample_data_token points at."""
    print(f"Looking up token: {sample_data_token} ...")

    try:
        sample_data_record = nusc.get('sample_data', sample_data_token)
    except KeyError:
        print(f"Error: token '{sample_data_token}' is not in the database. Please check the token.")
        return

    if sample_data_record['sensor_modality'] != 'camera':
        sensor_type = sample_data_record['sensor_modality']
        print(f"Error: this token belongs to a '{sensor_type}' sensor, not to a camera image.")
        return

    full_path = os.path.join(nusc.dataroot, sample_data_record['filename'])
    print(f"Full image path: {full_path}")

    if not os.path.exists(full_path):
        print(f"Error: the file does not exist on disk. Check the dataroot. Path: {full_path}")
        return

    try:
        image = Image.open(full_path)
        plt.figure(figsize=(16, 9))
        plt.imshow(image)
        title = (f"Sensor: {sample_data_record['channel']}\n"
                 f"Token: {sample_data_token}")
        plt.title(title)
        plt.axis('off')
        plt.tight_layout()
        plt.show()  # blocks until the window is closed

    except Exception as e:
        print(f"Unexpected error while displaying the image: {e}")


def main():
    """Load nuScenes and display the image of the requested token."""
    config = load_config()

    parser = argparse.ArgumentParser()
    parser.add_argument('--token', default=TOKEN_TO_VIEW)
    parser.add_argument('--dataroot', default=config.dataset.root)
    parser.add_argument('--version', default=config.dataset.version)
    args = parser.parse_args()

    print(f"Loading the nuScenes dataset ({args.version}) from {args.dataroot}...")
    try:
        nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
        print("Dataset loaded.")
    except Exception as e:
        print(f"Error while loading the nuScenes dataset: {e}")
        sys.exit(1)

    display_image_from_token(nusc, args.token)


if __name__ == '__main__':
    main()
