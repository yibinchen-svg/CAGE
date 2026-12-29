"""Colour rendering of the bitmask BEV labels written by the annotation stage."""

import os

import cv2
import numpy as np

from src.common.bev_geometry import darken_color

DRAW_ORDER = [11, 14, 13, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

CLASSES_COLOR = {}
CLASSES_COLOR.update({class_id: [0, 0, 255] for class_id in [0, 1, 2, 3, 4]})  # BGR: Red
CLASSES_COLOR.update({class_id: [0, 255, 0] for class_id in [5, 6, 7]})  # BGR: Green
CLASSES_COLOR.update({class_id: [255, 0, 0] for class_id in [8, 9]})  # BGR: Blue
CLASSES_COLOR.update({
    11: [100, 100, 100],
    12: [150, 100, 0],
    13: [0, 100, 150],
    14: [100, 0, 150],
})


def visualize_bev(labels, centerline_image, output_path):
    """Write the class masks and the centerlines of one frame as a colour image."""
    visual_labels = np.zeros((*labels.shape, 3), dtype=np.uint8)

    bright_area_mask = (labels & (1 << 10)) > 0

    for class_id in DRAW_ORDER:

        if class_id == 10 or class_id not in CLASSES_COLOR:
            continue

        bright_color = CLASSES_COLOR[class_id]
        dark_color = darken_color(bright_color)

        object_mask = (labels & (1 << class_id)) > 0

        if not object_mask.any():
            continue

        bright_part_mask = object_mask & bright_area_mask
        dark_part_mask = object_mask & ~bright_area_mask

        visual_labels[dark_part_mask] = dark_color
        visual_labels[bright_part_mask] = bright_color

    visual_labels[(centerline_image > 0)] = [255, 255, 255]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, visual_labels)
