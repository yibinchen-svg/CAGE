"""Annotation stage: rasterise every scene and dump the ego state and target dicts."""

import os

import numpy as np
from nuscenes import NuScenes
from nuscenes.map_expansion.map_api import NuScenesMap

from src.annotation.map_layers import load_map_data
from src.annotation.scene_processing import process_scene
from src.common.config import load_config
from third_party.stsu.nuscenes.utils import LOCATIONS


if __name__ == "__main__":

    config = load_config()

    dataroot = config.dataset.root
    nuscenes_version = config.dataset.version
    nuscenes = NuScenes(nuscenes_version, dataroot)

    map_data = {location: load_map_data(dataroot, location)
                for location in LOCATIONS}

    map_apis = {location: NuScenesMap(dataroot, location)
                for location in LOCATIONS}
    all_centers = {location: map_apis[location].discretize_centerlines(0.25)
                   for location in LOCATIONS}

    new_dict = dict()

    for key, center_list in all_centers.items():
        max_len = max(len(seq) for seq in center_list)
        min_val = min(np.min(seq) for seq in center_list)

        padded = np.ones((len(center_list), max_len, 3), dtype=np.float32)
        padded[:, :, 0:2] = min_val - 10000
        padded[:, :, 2] = 0

        for i, seq in enumerate(center_list):
            padded[i, :len(seq)] = seq

        new_dict[key] = padded

    print("Processing scenes...")

    ego_state_dict = {}
    target_dict = {}

    for scene in nuscenes.scene:
        process_scene(nuscenes, map_data, new_dict, scene, config, ego_state_dict, target_dict)

    print("Finished processing all scenes.")

    target_dict_path = os.path.dirname(config.paths.target_dict_path)
    target_dict_name = (f"target_dict_{config.annotation.group_size}_"
                        f"{config.annotation.interval}_{config.annotation.overlap}.npy")
    target_dict_path = os.path.join(target_dict_path, target_dict_name)

    np.save(config.paths.ego_state_path, ego_state_dict)
    np.save(target_dict_path, target_dict)

    print("Finished Generating annotations!")
