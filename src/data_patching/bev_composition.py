"""Builds the six-channel patched BEV raster of one frame.

The rough annotation stage stores the object channels and the map channels
separately; here they are collapsed into the raster the training code reads,
with the target object removed from the vehicle channel.
"""

import os

import cv2
import numpy as np
from PIL import Image

from src.common.bev_geometry import rotated_box_mask


def modify_bev(vehicle_mask, config, obj):
    """Erase the vehicle blob that belongs to ``obj`` from the vehicle channel."""
    bbox_mask = rotated_box_mask(
        obj["center"], obj["size"][:2], obj["yaw"],
        vehicle_mask.shape, config.bev.extents, config.bev.resolution,
    )

    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(
        vehicle_mask.astype(np.uint8), connectivity=8
    )

    best_iou = 0
    best_label = -1

    for label in range(1, num_labels):
        region_mask = labels == label
        inter = np.logical_and(region_mask, bbox_mask).sum()
        union = np.logical_or(region_mask, bbox_mask).sum()

        if union == 0:
            continue

        iou = inter / union
        if iou > best_iou:
            best_iou = iou
            best_label = label

    if best_label != -1:
        vehicle_mask[labels == best_label] = 0

    return vehicle_mask


def merge_bev(obj_labels, map_labels, centerline, config, obj):
    """Collapse the object and map channels into the six-channel patched raster."""
    assert obj_labels.shape[0] == 11, "obj_labels must have 11 channels"
    assert map_labels.shape[0] == 4, "map_labels must have 4 channels"

    H, W = obj_labels.shape[1], obj_labels.shape[2]
    merged = np.zeros((6, H, W), dtype=np.uint8)

    vehicle_mask = (np.any(obj_labels[0:5] > 0, axis=0)).astype(np.uint8)
    vehicle_mask = modify_bev(vehicle_mask, config, obj)
    merged[0] = vehicle_mask

    merged[1] = (np.any(obj_labels[5:8] > 0, axis=0)).astype(np.uint8)

    merged[2] = (np.any(obj_labels[8:10] > 0, axis=0)).astype(np.uint8)

    merged[3] = (centerline > 0).astype(np.uint8)

    merged[4] = ((map_labels[1] > 0) | (map_labels[2] > 0)).astype(np.uint8)

    merged[5] = ((map_labels[0] > 0) | (map_labels[3] > 0)).astype(np.uint8)

    return merged


def generate_bev(sample_token, config, obj):
    """Load the rough annotations of one frame and return its patched BEV raster."""
    obj_path = os.path.join(config.paths.dynamic_seg_root, f"{sample_token}.npy")
    map_path = os.path.join(config.paths.static_seg_root, f"{sample_token}.npy")
    centerline_path = os.path.join(config.paths.centerline_root, f"{sample_token}.png")

    obj_labels = np.load(obj_path)
    map_labels = np.load(map_path)
    centerline = np.array(Image.open(centerline_path).convert("I"))

    merged = merge_bev(obj_labels, map_labels, centerline, config, obj)
    return merged
