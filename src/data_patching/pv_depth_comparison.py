"""Figure comparing a frame and its annotated depth with the patched versions."""

import os

import cv2
import numpy as np


def visualize_pv_depth_comparison(
    config, sample_data_token, frame, modified_frame, modified_depth_map, output_path
):
    """Write a 2x2 figure of the original and the patched frame with their depth maps."""
    visual_depth_map_path = os.path.join(config.paths.visual_depth_root, f"{sample_data_token}.png")
    visual_depth_map = cv2.imread(visual_depth_map_path, cv2.IMREAD_UNCHANGED)

    h, w = frame.shape[:2]
    assert (h, w) == modified_frame.shape[:2], (
        f"Frame ({frame.shape}) and modified_frame ({modified_frame.shape}) "
        "must have the same H, W dimensions."
    )
    assert (h, w) == modified_depth_map.shape[:2], (
        f"Frame ({frame.shape}) and modified_depth_map ({modified_depth_map.shape}) "
        "must have the same H, W dimensions."
    )
    assert (h, w) == visual_depth_map.shape[:2], (
        f"Frame ({frame.shape}) and visual_depth_map ({visual_depth_map.shape}) "
        "must have the same H, W dimensions."
    )

    valid_abs = modified_depth_map > 0

    norm_abs = np.zeros_like(modified_depth_map, dtype=np.uint8)

    if np.any(valid_abs):
        mn, mx = modified_depth_map[valid_abs].min(), modified_depth_map[valid_abs].max()
        if mx > mn:
            norm_abs[valid_abs] = (
                (modified_depth_map[valid_abs] - mn) / (mx - mn) * 255
            ).astype(np.uint8)
        else:
            norm_abs[valid_abs] = 128

    visual_modified_depth_map = cv2.applyColorMap(norm_abs, cv2.COLORMAP_JET)
    visual_modified_depth_map[~valid_abs] = 0

    top_row = np.hstack([frame, visual_depth_map])
    bottom_row = np.hstack([modified_frame, visual_modified_depth_map])
    final_image = np.vstack([top_row, bottom_row])

    cv2.imwrite(output_path, final_image)
