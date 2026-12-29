"""Walks a nuScenes scene and writes every annotation product of its frames."""

import logging
import os

import cv2
import numpy as np
from nuscenes.utils.data_classes import LidarPointCloud

from src.annotation.agent_selection import select_proper_agent
from src.annotation.agent_tracks import process_agent_data
from src.annotation.bev_visualization import visualize_bev
from src.annotation.depth_maps import generate_depth_map
from src.annotation.ego_state import get_ego_state
from src.annotation.lidar_projection import transform_lidar_to_camera
from third_party.stsu.nuscenes import utils as nusc_utils
from third_party.stsu.utils import (
    encode_binary_labels,
    get_occlusion_mask,
    get_visible_mask,
    transform,
)


def process_scene(nuscenes, map_data, all_centers, scene, config, ego_state_dict, agent_dict):
    """Annotate every frame of one scene and store the agent groups of that scene."""
    logging.critical("WORKING ON SCENE " + str(scene["name"]))

    log = nuscenes.get("log", scene["log_token"])
    scene_map_data = map_data[log["location"]]
    centers = all_centers[log["location"]]

    first_sample_token = scene["first_sample_token"]

    samples = []
    obj_info_dict = {}

    former_sample_data_token = ""

    for sample in nusc_utils.iterate_samples(nuscenes, first_sample_token):
        sample_data_token = process_sample(nuscenes, scene_map_data, sample, config, centers,
                                           ego_state_dict, obj_info_dict,
                                           former_sample_data_token)

        samples.append(sample)
        former_sample_data_token = sample_data_token

    agent_dict[scene["log_token"]] = select_proper_agent(samples, obj_info_dict,
                                                         config.annotation.camera, config)


def process_sample(nuscenes, map_data, sample, config, centers, ego_state_dict, obj_info_dict,
                   former_sample_data_token):
    """Annotate one sample and record its ego state and its object infos."""
    lidar_data = nuscenes.get("sample_data", sample["data"]["LIDAR_TOP"])
    lidar_filepath = os.path.join(nuscenes.dataroot, lidar_data["filename"])
    lidar_pcl = LidarPointCloud.from_file(lidar_filepath)

    sample_data = nuscenes.get("sample_data", sample["data"][config.annotation.camera])
    ego_state, obj_infos = process_sample_data(nuscenes, map_data, sample_data, lidar_data,
                                               lidar_pcl, config, centers, obj_info_dict,
                                               former_sample_data_token)

    ego_state_dict[sample_data["token"]] = ego_state
    obj_info_dict[sample_data["token"]] = obj_infos

    return sample_data["token"]


def process_sample_data(nuscenes, map_data, sample_data, lidar_data, lidar_pcl, config, centers,
                        obj_info_dict, former_sample_data_token):
    """Write the segmentation, centerline and depth products of one frame."""
    sensor = nuscenes.get("calibrated_sensor", sample_data["calibrated_sensor_token"])
    intrinsics = np.array(sensor["camera_intrinsic"])

    cam_points = transform_lidar_to_camera(nuscenes, lidar_data, sample_data, lidar_pcl)

    map_masks = nusc_utils.get_map_masks(nuscenes,
                                         map_data,
                                         sample_data,
                                         config.bev.extents,
                                         config.bev.resolution)

    obj_entries, obj_masks = nusc_utils.get_object_masks(nuscenes,
                                                         sample_data,
                                                         config.bev.extents,
                                                         config.bev.resolution)

    map_masks = np.flip(map_masks, axis=1)

    vis_mask = get_visible_mask(intrinsics, sample_data["width"],
                                config.bev.extents, config.bev.resolution)

    occ_mask = np.uint8(~get_occlusion_mask(cam_points, config.bev.extents,
                                            config.bev.resolution))
    kernel = np.ones((5, 5), np.uint8)
    occ_mask = cv2.morphologyEx(occ_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    obj_masks[-1] = occ_mask * vis_mask
    obj_masks = np.flip(obj_masks, axis=1)

    output_map_path = os.path.join(config.paths.static_seg_root, sample_data["token"])
    output_obj_path = os.path.join(config.paths.dynamic_seg_root, sample_data["token"])

    os.makedirs(os.path.dirname(output_map_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_obj_path), exist_ok=True)

    np.save(output_map_path, map_masks.astype(np.uint8))
    np.save(output_obj_path, obj_masks.astype(np.uint8))

    img_centers, _ = nusc_utils.get_centerlines(nuscenes, centers, sample_data,
                                                config.bev.extents, config.bev.resolution,
                                                vis_mask)
    img_centers = cv2.flip(img_centers, 0)

    os.makedirs(config.paths.centerline_root, exist_ok=True)
    cv2.imwrite(os.path.join(config.paths.centerline_root, sample_data["token"] + ".png"),
                img_centers)

    masks = np.concatenate([obj_masks, map_masks], axis=0)
    labels = encode_binary_labels(masks)

    output_path = os.path.join(config.paths.visual_seg_root, sample_data["token"] + ".png")
    visualize_bev(labels, img_centers, output_path)

    output_depth_path = os.path.join(config.paths.depth_root, sample_data["token"] + ".npy")
    output_visual_depth_path = os.path.join(config.paths.visual_depth_root,
                                            sample_data["token"] + ".png")
    output_cam_points_path = os.path.join(config.paths.cam_points_root,
                                          sample_data["token"] + ".npy")
    output_visual_cam_points_path = os.path.join(config.paths.visual_cam_points_root,
                                                 sample_data["token"] + ".png")

    os.makedirs(os.path.dirname(output_depth_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_visual_depth_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_cam_points_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_visual_cam_points_path), exist_ok=True)

    generate_depth_map(nuscenes, sample_data, intrinsics, cam_points, output_depth_path,
                       output_visual_depth_path, output_cam_points_path,
                       output_visual_cam_points_path)

    ego_state = get_ego_state(nuscenes, sample_data)

    obj_infos = process_agent_data(nuscenes, obj_entries, obj_masks[-1], config, obj_info_dict,
                                   former_sample_data_token, ego_state)

    return ego_state, obj_infos
