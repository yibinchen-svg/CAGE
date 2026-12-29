"""Metric depth of a camera frame: Depth-Anything scaled against the LiDAR sweep."""

import os

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForDepthEstimation, AutoImageProcessor, pipeline

model_id = "depth-anything/Depth-Anything-V2-Large-hf"

model = AutoModelForDepthEstimation.from_pretrained(model_id)
processor = AutoImageProcessor.from_pretrained(model_id)

depth_pipeline = pipeline(
    task="depth-estimation",
    model=model,
    feature_extractor=processor,
    device=0 if torch.cuda.is_available() else -1,
)


def generate_depth_map(nuscenes, sample_data, intrinsics, cam_points, output_path,
                       output_visual_path, output_cam_points_path, output_visual_cam_points_path):
    """Write the LiDAR depth map, the metric depth map and one preview image of each."""
    width, height = sample_data["width"], sample_data["height"]
    cam_points_map = np.zeros((height, width), dtype=np.float32)

    uv = intrinsics @ cam_points.T
    uv = uv[:2] / uv[2]

    for i in range(uv.shape[1]):
        u, v, z = int(round(uv[0, i])), int(round(uv[1, i])), cam_points[i, 2]
        if 0 <= u < width and 0 <= v < height:
            if cam_points_map[v, u] == 0 or cam_points_map[v, u] > z:
                cam_points_map[v, u] = z

    np.save(output_cam_points_path, cam_points_map)

    valid_mask = cam_points_map > 0
    norm_depth = np.zeros((height, width), dtype=np.uint8)

    if np.any(valid_mask):
        min_d, max_d = cam_points_map[valid_mask].min(), cam_points_map[valid_mask].max()
        if max_d > min_d:
            norm_depth[valid_mask] = (
                (cam_points_map[valid_mask] - min_d) / (max_d - min_d) * 255
            ).astype(np.uint8)
        else:
            norm_depth[valid_mask] = 128

    colored = cv2.applyColorMap(norm_depth, cv2.COLORMAP_JET)
    colored[~valid_mask] = 0

    cv2.imwrite(output_visual_cam_points_path, colored)

    full_image_path = os.path.join(nuscenes.dataroot, sample_data["filename"])
    image = Image.open(full_image_path).convert("RGB")

    rel_depth = depth_pipeline(image)["depth"]
    rel_depth = np.array(rel_depth)
    rel_depth = cv2.resize(rel_depth, (width, height), interpolation=cv2.INTER_LINEAR)
    mask = valid_mask & (rel_depth > 0)

    scale = np.median(cam_points_map[mask] / (rel_depth[mask] + 1e-6))
    abs_depth = rel_depth * scale

    np.save(output_path, abs_depth)

    valid_abs = abs_depth > 0

    norm_abs = np.zeros_like(abs_depth, dtype=np.uint8)

    if np.any(valid_abs):
        min_abs, max_abs = abs_depth[valid_abs].min(), abs_depth[valid_abs].max()
        if max_abs > min_abs:
            norm_abs[valid_abs] = (
                (abs_depth[valid_abs] - min_abs) / (max_abs - min_abs) * 255
            ).astype(np.uint8)
        else:
            norm_abs[valid_abs] = 128

    colored_abs = cv2.applyColorMap(norm_abs, cv2.COLORMAP_JET)
    colored_abs[~valid_abs] = 0

    cv2.imwrite(output_visual_path, colored_abs)
