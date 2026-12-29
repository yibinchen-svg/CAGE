"""Absolute depth of a patched frame, recovered from a monocular depth estimate.

The relative depth predicted for the whole frame is turned into metres with a
single scale factor, taken over the pixels that still carry lidar depth and
were not touched by the object erasure.
"""

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation, pipeline

model_id = "depth-anything/Depth-Anything-V2-Large-hf"

model = AutoModelForDepthEstimation.from_pretrained(model_id)
processor = AutoImageProcessor.from_pretrained(model_id)

depth_pipeline = pipeline(
    task="depth-estimation",
    model=model,
    feature_extractor=processor,
    device=0 if torch.cuda.is_available() else -1,
)


def inpaint_depth_map(image, cam_points_map, mask):
    """Scale the predicted relative depth of ``image`` to metric depth."""
    height, width = image.shape[:2]

    image = Image.fromarray(image)

    rel_depth = depth_pipeline(image)["depth"]
    rel_depth = np.array(rel_depth)
    rel_depth = cv2.resize(rel_depth, (width, height), interpolation=cv2.INTER_LINEAR)

    valid_lidar_mask = cam_points_map > 0
    background_mask = mask == 0
    valid_rel_depth_mask = rel_depth > 0
    scale_calculation_mask = valid_lidar_mask & background_mask & valid_rel_depth_mask

    scale = np.median(
        cam_points_map[scale_calculation_mask] / (rel_depth[scale_calculation_mask] + 1e-8)
    )

    abs_depth = rel_depth * scale

    return abs_depth
