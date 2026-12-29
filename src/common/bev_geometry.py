"""Metric <-> pixel helpers for the BEV raster.

``extents`` follows the STSU convention ``[e0, e1, e2, e3]``: ``e0`` and ``e2``
bound the lateral axis, ``e1`` and ``e3`` the longitudinal one, so the default
``[-25, 1, 25, 50]`` covers 25 m to each side and 1 m to 50 m ahead of the ego
vehicle. Object poses are given in the nuScenes ego frame, x forward and y
left, with yaw measured counter-clockwise from x towards y.

A pixel is addressed as ``(column, row)``. The rasters are stored with the far
end at the top and the vehicle's left on the image left, so a metric point maps
to::

    column = (-y - e0) / resolution
    row    = (e3 - x) / resolution

Rotated boxes are built in the ego frame and mapped corner by corner. Rotating
a box in raster space instead swaps the two axes and turns every box by 90
degrees, which is easy to miss because the raster is close to square.

One approximation is left in place on purpose: the rasters themselves are
rendered by STSU in the camera frame (x right, z forward), while the helpers
here map ego-frame coordinates. The two differ by the camera mount transform,
a constant translation of roughly 1.7 m for CAM_FRONT. The VLM anchor
back-projection does use the full camera-to-vehicle matrix (see
``scripts/build_patched_dataset.py``); the box rasterisation does not, because
the offset is constant and the erasing step matches whole blobs by IoU.
"""

import cv2
import numpy as np
from matplotlib import path as mpl_path


def normalize_angle(angle):
    """Wrap an angle into (-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def darken_color(color, factor=0.5):
    """Scale every channel of a BGR colour, e.g. to shade occluded areas."""
    return [int(channel * factor) for channel in color]


def meters_to_pixel(center_m, extents, resolution):
    """Map a metric BEV point to raster coordinates ``(column, row)``."""
    point = np.asarray(center_m, dtype=np.float64).ravel()
    if point.size < 2:
        raise ValueError(f"a BEV point needs at least two components, got {point.shape}")
    return _map_points(point[:2][None, :], extents, resolution)[0]


def pixel_to_meters(pixel, extents, resolution):
    """Inverse of :func:`meters_to_pixel`."""
    column, row = np.asarray(pixel, dtype=np.float64).ravel()[:2]
    x = extents[3] - row * resolution
    y = -(column * resolution + extents[0])
    return np.array([x, y], dtype=np.float64)


def _map_points(points_m, extents, resolution):
    points = np.atleast_2d(np.asarray(points_m, dtype=np.float64))
    columns = (-points[:, 1] - extents[0]) / resolution
    rows = (extents[3] - points[:, 0]) / resolution
    return np.stack([columns, rows], axis=1)


def box_corners_m(center_m, size_m, yaw_rad):
    """Corners of a rotated box in the ego frame, ordered around the box.

    ``size_m`` is ``(length, width)`` and the length runs along the heading.
    """
    half_length, half_width = size_m[0] / 2.0, size_m[1] / 2.0
    local = np.array(
        [
            [half_length, half_width],
            [half_length, -half_width],
            [-half_length, -half_width],
            [-half_length, half_width],
        ],
        dtype=np.float64,
    )
    cos_yaw, sin_yaw = np.cos(yaw_rad), np.sin(yaw_rad)
    rotation = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]], dtype=np.float64)
    center = np.asarray(center_m, dtype=np.float64).ravel()[:2]
    return local @ rotation.T + center


def box_corners_px(center_m, size_m, yaw_rad, extents, resolution):
    """Pixel corners (int32) of a rotated box, ready for ``cv2`` drawing."""
    corners = _map_points(box_corners_m(center_m, size_m, yaw_rad), extents, resolution)
    return np.round(corners).astype(np.int32)


def rotated_box_mask(center_m, size_m, yaw_rad, map_shape, extents, resolution):
    """Boolean mask of a rotated box rasterised into ``map_shape`` (H, W)."""
    corners = _map_points(box_corners_m(center_m, size_m, yaw_rad), extents, resolution)
    grid_y, grid_x = np.meshgrid(np.arange(map_shape[1]), np.arange(map_shape[0]))
    polygon = mpl_path.Path(corners)
    inside = polygon.contains_points(np.vstack([grid_x.ravel(), grid_y.ravel()]).T)
    return inside.reshape(map_shape)


def draw_rotated_box(image_bgr, center_m, size_m, yaw_rad, color_bgr, extents, resolution, alpha=0.65):
    """Blend a translucent rotated box into ``image_bgr`` in place."""
    if not (np.all(np.isfinite(center_m)) and np.all(np.isfinite(size_m)) and np.isfinite(yaw_rad)):
        return
    corners = box_corners_px(center_m, size_m, yaw_rad, extents, resolution)
    overlay = image_bgr.copy()
    cv2.fillPoly(overlay, [corners], color_bgr)
    cv2.addWeighted(overlay, alpha, image_bgr, 1 - alpha, 0, image_bgr)
    thickness = max(1, image_bgr.shape[0] // 400)
    cv2.polylines(image_bgr, [corners], isClosed=True, color=(0, 0, 0), thickness=thickness)
