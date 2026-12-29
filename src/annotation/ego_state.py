"""Ego motion of a camera frame, the reference the object poses are made relative to."""

import numpy as np
from pyquaternion import Quaternion


def get_ego_state(nuscenes, sample_data):
    """Return the ego velocity in the vehicle frame and the ego yaw of one frame."""
    ego_pose = nuscenes.get("ego_pose", sample_data["ego_pose_token"])

    curr_time = sample_data["timestamp"] / 1e6
    curr_pos = np.array(ego_pose["translation"])
    curr_rot = Quaternion(ego_pose["rotation"])
    curr_yaw = curr_rot.yaw_pitch_roll[0]

    prev_token = sample_data["prev"]

    if prev_token == "":
        vel_local = np.array([0.0, 0.0, 0.0])
    else:
        prev_data = nuscenes.get("sample_data", prev_token)
        prev_pose = nuscenes.get("ego_pose", prev_data["ego_pose_token"])

        prev_time = prev_data["timestamp"] / 1e6
        dt = curr_time - prev_time
        prev_pos = np.array(prev_pose["translation"])

        vel_global = (curr_pos - prev_pos) / dt
        rotation_inv = np.linalg.inv(curr_rot.rotation_matrix)
        vel_local = rotation_inv @ vel_global

    ego_state = {
        "sample_token": sample_data["sample_token"],
        "v": vel_local,
        "yaw": float(curr_yaw),
    }

    return ego_state
