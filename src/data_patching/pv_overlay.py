"""Overlay of the erased-object mask and the projected box on a frame stack."""

import os

import cv2
import numpy as np


def visualize_modified_pv(config, images, masks, test_masks, video_id, instance_token):
    """Save the frames of one group with the predicted and projected masks blended in."""
    processed_images = []

    for image, mask, test_mask in zip(images, masks, test_masks):
        image = image.copy().astype(np.float32) / 255.0
        mask = (mask > 0).astype(np.uint8)
        test_mask = (test_mask > 0).astype(np.uint8)

        overlay = image.copy()
        overlay[mask > 0] = overlay[mask > 0] * 0.5 + np.array([1.0, 0.0, 0.0]) * 0.5
        overlay[test_mask > 0] = overlay[test_mask > 0] * 0.5 + np.array([0.0, 1.0, 0.0]) * 0.5

        final_image = (overlay * 255).astype(np.uint8)
        final_image = cv2.cvtColor(final_image, cv2.COLOR_RGB2BGR)

        processed_images.append(final_image)

    full_image = np.vstack(processed_images)

    os.makedirs(config.paths.visual_modified_pv_root, exist_ok=True)
    save_path = os.path.join(
        config.paths.visual_modified_pv_root, f"{video_id}_{instance_token}.png"
    )
    cv2.imwrite(save_path, full_image)
