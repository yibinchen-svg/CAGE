"""Side-by-side figure of the annotated BEV and the patched one."""

import cv2
import numpy as np

DRAW_ORDER = [5, 4, 0, 1, 2, 3]

CLASSES_COLOR = {
    0: [0, 0, 255],
    1: [0, 255, 0],
    2: [255, 0, 0],
    3: [255, 255, 255],
    4: [0, 100, 150],
    5: [100, 100, 100],
}


def visualize_bev_comparison(visual_segs, modified_bevs, output_path):
    """Stack the annotated/patched BEV pairs of one group into a single image."""
    pair_images = []

    for visual_seg, modified_bev in zip(visual_segs, modified_bevs):
        assert visual_seg.shape[:2] == modified_bev.shape[1:], "unmatched size"

        modified_visual_seg = np.zeros((*modified_bev.shape[1:], 3), dtype=np.uint8)

        for class_id in DRAW_ORDER:
            if class_id not in CLASSES_COLOR:
                continue

            color = CLASSES_COLOR[class_id]
            tmp_mask = modified_bev[class_id] > 0
            modified_visual_seg[tmp_mask] = color

        pair_image = np.hstack([visual_seg, modified_visual_seg])
        pair_images.append(pair_image)

    final_image = np.vstack(pair_images)

    cv2.imwrite(output_path, final_image)
