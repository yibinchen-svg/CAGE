"""Instance mask of the object that was erased from a perspective frame.

The mask comes from a nuImages-trained Cascade Mask R-CNN: the prediction that
overlaps the projected 3D box of the target object most is taken as the region
to erase.
"""

from pathlib import Path

import cv2
import numpy as np
from mmcv import Config
from mmdet.apis import inference_detector, init_detector
from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.utils.data_classes import Box
from nuscenes.utils.geometry_utils import view_points
from pycocotools import mask as mask_utils
from pyquaternion import Quaternion

MMDET_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "mmdet"
CONFIG_FILE = str(MMDET_ROOT / "cascade_mask_rcnn_r50_fpn_1x_nuim.py")
CHECKPOINT_FILE = str(next(MMDET_ROOT.glob("cascade_mask_rcnn_r50_fpn_1x_nuim_*.pth")))

config = Config.fromfile(CONFIG_FILE)
MODEL = init_detector(CONFIG_FILE, CHECKPOINT_FILE, device="cuda:0")

NUIMAGES_CATEGORIES = [
    "car",
    "truck",
    "trailer",
    "bus",
    "construction_vehicle",
    "bicycle",
    "motorcycle",
    "pedestrian",
    "traffic_cone",
    "barrier",
]
CLASS2ID = {name: i for i, name in enumerate(NUIMAGES_CATEGORIES)}


def get_KT(nuscenes, sample_data_token):
    """Projection matrix from the vehicle frame onto the image plane."""
    sample_data = nuscenes.get("sample_data", sample_data_token)
    calib = nuscenes.get("calibrated_sensor", sample_data["calibrated_sensor_token"])

    R = Quaternion(calib["rotation"]).rotation_matrix
    t = np.array(calib["translation"]).reshape(3, 1)

    R_inv = R.T
    t_inv = -R_inv @ t
    Rt = np.hstack((R_inv, t_inv))

    K = np.array(calib["camera_intrinsic"])

    KT = K @ Rt
    return KT


def safe_decode_mask(mask_data):
    """Decode a detector mask, whatever encoding it arrives in."""
    if isinstance(mask_data, np.ndarray):
        if mask_data.dtype == np.bool_:
            return mask_data
        return (mask_data > 0).astype(bool)
    if isinstance(mask_data, dict) and "counts" in mask_data and "size" in mask_data:
        decoded = mask_utils.decode(mask_data)
        if decoded.ndim == 3:
            decoded = decoded[:, :, 0]
        return decoded.astype(bool)
    raise TypeError(f"Unsupported mask type: {type(mask_data)}")


def mark_erased_object(nuscenes, image, sample_data_token, obj, objs):
    """Return the predicted mask of ``obj`` and the mask of its projected 3D box."""
    sample_data = nuscenes.get("sample_data", sample_data_token)
    calib = nuscenes.get("calibrated_sensor", sample_data["calibrated_sensor_token"])

    KT = get_KT(nuscenes, sample_data_token)

    bbox_results, segm_results = inference_detector(MODEL, image)

    target_category_name_full = nuscenes.get("sample_annotation", obj["token"])["category_name"]
    target_detection_name = category_to_detection_name(target_category_name_full)
    target_label_id = CLASS2ID.get(target_detection_name)

    gt_box = Box(center=obj["center"], size=obj["size"], orientation=Quaternion(obj["yaw"]))
    gt_corners = view_points(gt_box.corners(), KT, normalize=True)[:2, :].T.astype(np.int32)
    pseudo_gt_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(pseudo_gt_mask, gt_corners, 1)

    best_iou = 0
    best_mask_bool = None

    print(target_detection_name)

    if target_label_id is None or target_label_id >= len(segm_results):
        return np.zeros_like(image[:, :, 0], dtype=np.uint8), pseudo_gt_mask

    candidate_masks_encoded = segm_results[target_label_id]

    if len(candidate_masks_encoded) == 0:
        print(f"Warning: No predictions found for class '{target_detection_name}'.")

    for pred_mask_encoded in candidate_masks_encoded:
        try:
            pred_mask_bool_decoded = safe_decode_mask(pred_mask_encoded)
        except Exception as e:
            print(f"Segmentation decoding failed: {e}")
            continue

        intersection = np.logical_and(pseudo_gt_mask, pred_mask_bool_decoded).sum()
        union = np.logical_or(pseudo_gt_mask, pred_mask_bool_decoded).sum()

        iou = intersection / union if union > 0 else 0

        if iou > best_iou:
            best_iou = iou
            best_mask_bool = pred_mask_bool_decoded

    if best_iou < 0.1:
        best_mask_bool = None

    if best_mask_bool is None:
        return np.zeros_like(image[:, :, 0], dtype=np.uint8), pseudo_gt_mask

    mask = best_mask_bool.astype(np.float32)
    mask_resized = cv2.resize(
        mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
    )
    mask_uint8 = (mask_resized > 0.5).astype(np.uint8) * 255

    return mask_uint8, pseudo_gt_mask
