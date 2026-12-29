"""Projects a LiDAR sweep into the frame of the camera that looks at it."""

import numpy as np
from pyquaternion import Quaternion


def transform_lidar_to_camera(nuscenes, lidar_data, camera_data, point_cloud):
    """Return the LiDAR points in the camera frame, keeping only the ones in front of it."""
    cs_lidar_rec = nuscenes.get("calibrated_sensor", lidar_data["calibrated_sensor_token"])
    point_cloud.rotate(Quaternion(cs_lidar_rec["rotation"]).rotation_matrix)
    point_cloud.translate(np.array(cs_lidar_rec["translation"]))

    pose_lidar_rec = nuscenes.get("ego_pose", lidar_data["ego_pose_token"])
    point_cloud.rotate(Quaternion(pose_lidar_rec["rotation"]).rotation_matrix)
    point_cloud.translate(np.array(pose_lidar_rec["translation"]))

    pose_cam_rec = nuscenes.get("ego_pose", camera_data["ego_pose_token"])
    point_cloud.translate(-np.array(pose_cam_rec["translation"]))
    point_cloud.rotate(Quaternion(pose_cam_rec["rotation"]).rotation_matrix.T)

    cs_cam_rec = nuscenes.get("calibrated_sensor", camera_data["calibrated_sensor_token"])
    point_cloud.translate(-np.array(cs_cam_rec["translation"]))
    point_cloud.rotate(Quaternion(cs_cam_rec["rotation"]).rotation_matrix.T)

    points_in_camera_frame = point_cloud.points[:3, :].T
    valid_mask = points_in_camera_frame[:, 2] > 0

    return points_in_camera_frame[valid_mask]
