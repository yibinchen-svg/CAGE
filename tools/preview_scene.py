"""Play the CAM_FRONT frames of one nuScenes scene in an OpenCV window."""

import argparse
import os

import cv2
from nuscenes.nuscenes import NuScenes

from src.common.config import load_config

SCENE_NAME = 'scene-0830'


def show_cam_front_sequence(nusc, scene_name_or_index, delay_ms=300):
    """Show every CAM_FRONT frame of a scene until ESC is pressed."""
    if isinstance(scene_name_or_index, int):
        scene = nusc.scene[scene_name_or_index]
    else:
        matches = [s for s in nusc.scene if scene_name_or_index in s['name']]
        if not matches:
            raise ValueError(f"Scene {scene_name_or_index} not found.")
        scene = matches[0]

    sample_token = scene['first_sample_token']

    while sample_token:
        sample = nusc.get('sample', sample_token)
        cam_token = sample['data']['CAM_FRONT']
        cam_data = nusc.get('sample_data', cam_token)
        img_path = os.path.join(nusc.dataroot, cam_data['filename'])

        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, (1280, 720))  # optional downscale for the preview window
            cv2.imshow('CAM_FRONT Sequence', img)
            key = cv2.waitKey(delay_ms)
            if key == 27:  # ESC
                break
        else:
            print(f"Failed to read image: {img_path}")

        sample_token = sample['next']

    cv2.destroyAllWindows()


if __name__ == '__main__':
    config = load_config()

    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', default=SCENE_NAME)
    parser.add_argument('--delay-ms', type=int, default=300)
    args = parser.parse_args()

    nusc = NuScenes(version=config.dataset.version, dataroot=config.dataset.root, verbose=True)
    show_cam_front_sequence(nusc, args.scene, delay_ms=args.delay_ms)
