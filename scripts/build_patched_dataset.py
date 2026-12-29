"""Builds the patched dataset: one .npz per sample group, plus its visualisations."""

import os
import sys

_scripts_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_scripts_dir)
_propainter_root = os.path.join(_project_root, "third_party", "propainter")

if _propainter_root not in sys.path:
    sys.path.insert(0, _propainter_root)

import cv2
import numpy as np
from nuscenes import NuScenes
from pyquaternion import Quaternion

from src.common.config import load_config
from src.data_patching.bev_comparison import visualize_bev_comparison
from src.data_patching.bev_composition import generate_bev


def get_KT(nuscenes, sample_data_token):
    """Projection matrix from the vehicle frame onto the image plane."""
    sample_data = nuscenes.get("sample_data", sample_data_token)
    calib = nuscenes.get("calibrated_sensor", sample_data["calibrated_sensor_token"])

    R = Quaternion(calib["rotation"]).rotation_matrix
    t = np.array(calib["translation"]).reshape(3, 1)

    R_inv = R.T
    t_inv = -R_inv @ t
    Rt = np.hstack((R_inv, t_inv))

    K = np.array(calib["camera_intrinsic"])

    KT = K @ Rt
    return KT


if __name__ == "__main__":
    config = load_config()

    dataroot = config.dataset.root
    nuscenes_version = config.dataset.version
    nuscenes = NuScenes(nuscenes_version, dataroot)

    os.makedirs(config.paths.boston_dataset_root, exist_ok=True)
    os.makedirs(config.paths.singapore_dataset_root, exist_ok=True)

    group_id_boston = 0
    group_id_singapore = 0
    visual_counter = 0

    folder = os.path.dirname(config.paths.target_dict_path)
    file = [f for f in os.listdir(folder) if "target_dict" in f and f.endswith(".npy")][0]
    data_dict = np.load(os.path.join(folder, file), allow_pickle=True).item()

    os.makedirs(config.paths.visual_seg_comparison_root, exist_ok=True)

    ego_state_dict = np.load(config.paths.ego_state_path, allow_pickle=True).item()

    for log_token, group_list in data_dict.items():
        log_record = nuscenes.get("log", log_token)
        location = log_record["location"]
        if location == "boston-seaport":
            root_dir = config.paths.boston_dataset_root
            group_id_counter = group_id_boston

        elif location in ["singapore-onenorth", "singapore-hollandvillage", "singapore-queenstown"]:
            root_dir = config.paths.singapore_dataset_root
            group_id_counter = group_id_singapore
        else:
            raise ValueError(f"Unknown location '{location}' for token {log_token}")

        for group in group_list:
            all_lengths = [
                len(obj_list)
                for token_objs_dict in group.values()
                for obj_list in token_objs_dict.values()
            ]

            assert all(l == all_lengths[0] for l in all_lengths), (
                f"Inconsistent object list lengths in group: {all_lengths}"
            )

            if not any(group[k] for k in group):
                continue

            for i in range(len(next(iter(next(iter(group.values())).values())))):
                group_id_counter += 1
                visual_counter += 1

                print(f"Processing {location} dataset {group_id_counter} / {visual_counter}")

                bevs = []
                ego_states = []
                target_infos = []
                sample_data_tokens = []

                for sample_token, token_objs_dict in group.items():
                    for sample_data_token, obj_list in token_objs_dict.items():
                        bev = generate_bev(
                            sample_data_token, config, token_objs_dict[sample_data_token][i]
                        )
                        bevs.append(bev)

                        ego_state = ego_state_dict[sample_data_token]
                        ego_states.append(ego_state)

                        target_info = token_objs_dict[sample_data_token][i]
                        target_infos.append(target_info)

                        sample_data_tokens.append(sample_data_token)

                Ks = []
                calibs = []
                KTs = []
                visual_segs = []

                instance_token = target_infos[0]["instance_token"]

                for sample_data_token in sample_data_tokens:
                    sample_data = nuscenes.get("sample_data", sample_data_token)

                    sensor = nuscenes.get("calibrated_sensor", sample_data["calibrated_sensor_token"])
                    calib = np.array(sensor["camera_intrinsic"])

                    rotation_q = Quaternion(sensor["rotation"])
                    R = rotation_q.rotation_matrix
                    t = np.array(sensor["translation"]).reshape(3, 1)

                    T_v_from_c = np.eye(4)
                    T_v_from_c[:3, :3] = R
                    T_v_from_c[:3, 3] = t.flatten()

                    P_bev_from_v = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])

                    K = P_bev_from_v @ T_v_from_c

                    Ks.append(K)
                    calibs.append(calib)
                    KTs.append(get_KT(nuscenes, sample_data_token))

                    visual_seg_path = os.path.join(
                        config.paths.visual_seg_root, sample_data_token + ".png"
                    )
                    visual_segs.append(cv2.imread(visual_seg_path, cv2.IMREAD_UNCHANGED))

                output_visual_seg_comparison_path = os.path.join(
                    config.paths.visual_seg_comparison_root,
                    str(sample_data_tokens[0] + str(instance_token)) + ".png",
                )
                visualize_bev_comparison(visual_segs, bevs, output_visual_seg_comparison_path)

                pv_appearance = sum(d.get("type") == 0 for d in target_infos)
                bev_appearance = sum(d.get("type") == 0 or d.get("type") == 1 for d in target_infos)

                packed_info = {
                    "location": location,
                    "sample_data_tokens": sample_data_tokens,
                    "Ks": Ks,
                    "calibs": calibs,
                    "KTs": KTs,
                    "bevs": bevs,
                    "pv_apearance": pv_appearance,
                    "bev_appearance": bev_appearance,
                    "target_infos": target_infos,
                    "ego_states": ego_states,
                }

                output_path = os.path.join(
                    root_dir,
                    f"{group_id_counter:08d}_{sample_data_tokens[0]}_{instance_token}_"
                    f"{bev_appearance}_{pv_appearance}.npz",
                )

                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                np.savez_compressed(output_path, **packed_info)

        if location == "boston-seaport":
            group_id_boston = group_id_counter

        elif location in ["singapore-onenorth", "singapore-hollandvillage", "singapore-queenstown"]:
            group_id_singapore = group_id_counter
