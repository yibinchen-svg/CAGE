import argparse
import os
import warnings

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.common.bev_geometry import draw_rotated_box, rotated_box_mask
from src.common.collate import collate_batch
from src.common.config import load_config
from src.common.dataset_stats import load_or_compute_stats
from src.common.trajectories import ade_fde, extract_best_trajectory
from src.models.dataset import StructuredVideoObjectDataset
from src.models.refinement_network import build_model

CONFIG = load_config()
MAP_EXTENTS_METERS = CONFIG.bev.extents
MAP_RESOLUTION = CONFIG.bev.resolution


def _as_list(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, np.ndarray):
        if value.ndim == 0 and value.dtype == object:
            return value.item()
        return value.tolist()
    return value


def _first_scalar(value, default=0):
    array = np.asarray(value).ravel()
    if array.size == 0:
        return default
    try:
        return array.astype(np.float64)[0].item()
    except Exception:
        return default


def collate_with_filenames(batch):
    """Collate that keeps the sample file names, needed to re-open the sources."""
    return collate_batch(batch, with_filenames=True)


def modify_bev_mask(vehicle_mask, target_info):
    """Remove the vehicle that matches ``target_info`` from a vehicle mask.

    The matching component is found by IoU against the target box, which is
    what the reference `modify_bev` implementation does.
    """
    yaw = _first_scalar(target_info.get("yaw", 0.0))
    size = target_info["size"][:2]

    bbox_mask = rotated_box_mask(
        target_info["center"], size, yaw, vehicle_mask.shape, MAP_EXTENTS_METERS, MAP_RESOLUTION
    )

    num_labels, labels = cv2.connectedComponentsWithStats(
        vehicle_mask.astype(np.uint8), connectivity=8
    )[:2]
    best_iou, best_label = 0, -1

    for label in range(1, num_labels):
        region_mask = labels == label
        inter = np.logical_and(region_mask, bbox_mask).sum()
        union = np.logical_or(region_mask, bbox_mask).sum()
        if union == 0:
            continue
        iou = inter / union
        if iou > best_iou:
            best_iou, best_label = iou, label

    modified_mask = vehicle_mask.copy()
    if best_label != -1:
        modified_mask[labels == best_label] = 0

    return modified_mask


def render_background_from_parts(dynamic_seg_path, static_seg_path, target_info_for_erasing=None):
    """Build the BEV background on the fly from the dynamic and static segmentation.

    When ``target_info_for_erasing`` is given the target vehicle is removed from
    the dynamic layer first.
    """
    obj_labels = np.load(dynamic_seg_path)
    map_labels = np.load(static_seg_path)
    height, width = obj_labels.shape[1], obj_labels.shape[2]

    # Drivable area in dark grey, boundaries in light grey.
    vis = np.zeros((height, width, 3), dtype=np.uint8)
    drivable_mask = (map_labels[1] > 0) | (map_labels[2] > 0)
    boundary_mask = (map_labels[0] > 0) | (map_labels[3] > 0)
    vis[drivable_mask] = [40, 40, 40]
    vis[boundary_mask] = [200, 200, 200]

    # Vehicles in mid grey, pedestrians in blue, other movable objects in green.
    vehicle_mask = (np.any(obj_labels[0:5] > 0, axis=0)).astype(np.uint8)
    ped_mask = np.any(obj_labels[5:8] > 0, axis=0)
    other_movable_mask = np.any(obj_labels[8:10] > 0, axis=0)

    if target_info_for_erasing:
        vehicle_mask = modify_bev_mask(vehicle_mask, target_info_for_erasing)

    vis[vehicle_mask > 0] = [128, 128, 128]
    vis[ped_mask] = [200, 0, 0]
    vis[other_movable_mask] = [0, 200, 0]

    return vis


def create_comparison_image(
    background_images, erased_backgrounds, gt_infos, model_pred, baseline_pred
):
    """Stack ground truth, baseline and model boxes over the rendered backgrounds."""
    num_frames = len(background_images)
    if num_frames == 0:
        return None, (0, 0), (0, 0)
    height, width, _ = background_images[0].shape

    def _get_pos(obj):
        key = "pos" if "pos" in obj else "center"
        return np.asarray(obj[key], dtype=np.float32).ravel()[:2]

    gt_infos_list = _as_list(gt_infos)
    gt_traj_pos = np.array([_get_pos(info) for info in gt_infos_list], dtype=np.float32)
    gt_traj_yaw = np.array(
        [_first_scalar(info.get("yaw", 0.0)) for info in gt_infos_list], dtype=np.float32
    )
    gt_size = np.asarray(gt_infos_list[-1].get("size", [4.0, 1.8]), dtype=np.float32).ravel()[:2]

    model_traj_yaw = np.asarray(model_pred["pred_yaw_sequence"], dtype=np.float32).reshape(-1)
    baseline_traj_yaw = np.asarray(baseline_pred["pred_yaw_sequence"], dtype=np.float32).reshape(-1)

    model_traj_pos = np.asarray(model_pred["pred_pos_sequence"], dtype=np.float32)
    model_size = np.asarray(model_pred["pred_size"], dtype=np.float32).ravel()[:2]
    baseline_traj_pos = np.asarray(baseline_pred["pred_pos_sequence"], dtype=np.float32)
    baseline_size = np.asarray(baseline_pred["pred_size"], dtype=np.float32).ravel()[:2]

    color_gold = (0, 215, 255)

    rows_frames = []
    sources = [
        (background_images, gt_traj_pos, gt_traj_yaw, gt_size),
        (erased_backgrounds, baseline_traj_pos, baseline_traj_yaw, baseline_size),
        (erased_backgrounds, model_traj_pos, model_traj_yaw, model_size),
    ]

    baseline_pred_is_valid = np.all(np.isfinite(baseline_traj_pos))
    model_pred_is_valid = np.all(np.isfinite(model_traj_pos))

    for row_index, (bg_imgs, pos_traj, yaw_traj, size) in enumerate(sources):
        frames = []
        is_pred_row_and_invalid = row_index > 0 and not (
            baseline_pred_is_valid if row_index == 1 else model_pred_is_valid
        )

        num_steps = min(num_frames, len(pos_traj), len(yaw_traj))
        for step in range(num_steps):
            frame = bg_imgs[step].copy()
            if not is_pred_row_and_invalid:
                draw_rotated_box(
                    frame,
                    pos_traj[step],
                    size,
                    yaw_traj[step],
                    color_gold,
                    MAP_EXTENTS_METERS,
                    MAP_RESOLUTION,
                )
            frames.append(frame)
        if len(frames) < num_frames:
            frames.extend(
                [np.zeros((height, width, 3), dtype=np.uint8)] * (num_frames - len(frames))
            )
        rows_frames.append(frames)

    col_spacer = np.ones((height, 5, 3), dtype=np.uint8) * 255
    rows_stitched = [
        cv2.hconcat([item for frame in row for item in (frame, col_spacer)][:-1])
        for row in rows_frames
        if row
    ]
    row_spacer = np.ones((10, rows_stitched[0].shape[1], 3), dtype=np.uint8) * 255
    composite_img = cv2.vconcat(
        [rows_stitched[0], row_spacer, rows_stitched[1], row_spacer, rows_stitched[2]]
    )

    model_ade, model_fde = ade_fde(gt_traj_pos, model_traj_pos)
    base_ade, base_fde = ade_fde(gt_traj_pos, baseline_traj_pos)

    font, font_scale, thick = (
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.4, height / 300.0),
        1 if height < 200 else 2,
    )
    y_positions = [height * 2 + 10, height * 3 + 20]

    if baseline_pred_is_valid:
        txt_base = f"Baseline Prediction | mADE: {base_ade:.2f}, mFDE: {base_fde:.2f}"
    else:
        txt_base = "Baseline Prediction: FAILED (Invalid Data)"
    cv2.putText(
        composite_img,
        txt_base,
        (10, int(y_positions[0] - (font_scale * 20))),
        font,
        font_scale,
        (0, 255, 255),
        thick,
        cv2.LINE_AA,
    )

    if model_pred_is_valid:
        txt_model = f"Model Prediction | mADE: {model_ade:.2f}, mFDE: {model_fde:.2f}"
    else:
        txt_model = "Model Prediction: FAILED (Invalid Data)"
    cv2.putText(
        composite_img,
        txt_model,
        (10, int(y_positions[1] - (font_scale * 20))),
        font,
        font_scale,
        (0, 255, 255),
        thick,
        cv2.LINE_AA,
    )

    return composite_img, (model_ade, model_fde), (base_ade, base_fde)


def run_inference_and_visualize(
    args,
    original_data_dir,
    dynamic_seg_dir,
    static_seg_dir,
    model_path,
    baseline_path,
    output_good_dir,
    output_bad_dir,
    batch_size=8,
    num_workers=0,
    pin_memory=False,
):
    """Run both checkpoints over a dataset and write the comparison figures."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n--- Using device: {device} ---")
    print(f"--- Comparing: {os.path.basename(model_path)} vs {os.path.basename(baseline_path)} ---")

    model = build_model().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    baseline_model = build_model().to(device)
    baseline_model.load_state_dict(torch.load(baseline_path, map_location=device))
    baseline_model.eval()

    stats_data = load_or_compute_stats(original_data_dir)
    config = type("TempConfig", (), {"stats_data": stats_data})

    class InferenceDataset(StructuredVideoObjectDataset):
        def __getitem__(self, index):
            filename = self.file_list[index]
            data = super().__getitem__(index)
            return (*data, os.path.basename(filename)) if data is not None else None

    full_dataset = InferenceDataset(root_dir=original_data_dir, config=config, mode="finetune")
    print(f"Processing all {len(full_dataset)} valid samples in 'finetune' mode.")
    os.makedirs(output_good_dir, exist_ok=True)
    os.makedirs(output_bad_dir, exist_ok=True)

    data_loader = DataLoader(
        full_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_with_filenames,
        pin_memory=pin_memory,
    )

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Inferencing and generating comparison images"):
            if batch is None:
                continue
            bev_frames, input_size, input_location, targets, mask, filenames = batch
            bev_frames = bev_frames.to(device)
            input_size = input_size.to(device)
            input_location = input_location.to(device)
            mask = mask.to(device)

            try:
                model_outputs = model(bev_frames, input_size, input_location, location_mask=mask)
                baseline_outputs = baseline_model(
                    bev_frames, input_size, input_location, location_mask=mask
                )
            except Exception as error:
                print(f"Prediction model inference failed: {error}")
                continue

            seq_lengths = mask.sum(dim=1).cpu().numpy()
            model_preds = extract_best_trajectory(model_outputs, seq_lengths)
            baseline_preds = extract_best_trajectory(baseline_outputs, seq_lengths)

            for index, filename in enumerate(filenames):
                try:
                    npz_path = os.path.join(original_data_dir, filename)
                    original_data = np.load(npz_path, allow_pickle=True)
                    sample_data_tokens = _as_list(original_data.get("sample_data_tokens"))
                    if not sample_data_tokens:
                        continue
                    tinfos_list = _as_list(original_data["target_infos"])
                    if not tinfos_list:
                        continue

                    background_images, erased_backgrounds = [], []
                    for frame_idx, token in enumerate(sample_data_tokens):
                        dyn_path = os.path.join(dynamic_seg_dir, token + ".npy")
                        sta_path = os.path.join(static_seg_dir, token + ".npy")
                        if not os.path.exists(dyn_path) or not os.path.exists(sta_path):
                            warnings.warn(
                                f"Skipping frame {token}: segmentation files are missing."
                            )
                            continue

                        bg_with_gt = render_background_from_parts(dyn_path, sta_path)
                        bg_erased = render_background_from_parts(
                            dyn_path, sta_path, tinfos_list[frame_idx]
                        )
                        background_images.append(bg_with_gt)
                        erased_backgrounds.append(bg_erased)

                    if not background_images:
                        continue

                    composite_img, model_metrics, baseline_metrics = create_comparison_image(
                        background_images,
                        erased_backgrounds,
                        tinfos_list,
                        model_preds[index],
                        baseline_preds[index],
                    )
                    if composite_img is None:
                        continue

                    model_fde, baseline_fde = float(model_metrics[1]), float(baseline_metrics[1])
                    run_name = os.path.basename(os.path.dirname(model_path))
                    out_dir = os.path.join(
                        output_good_dir if model_fde < baseline_fde else output_bad_dir, run_name
                    )
                    os.makedirs(out_dir, exist_ok=True)
                    fname = filename.replace(
                        ".npz", f"_mFDE_{model_fde:.2f}_vs_{baseline_fde:.2f}.png"
                    )
                    output_path = os.path.join(out_dir, fname)
                    cv2.imwrite(output_path, composite_img)

                except Exception as error:
                    print(f"\nError processing file '{filename}': {error}")


if __name__ == "__main__":
    import torch.multiprocessing as mp

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    parser = argparse.ArgumentParser(
        description="Run BEV trajectory inference and write the comparison figures"
    )

    parser.add_argument(
        "--dynamic_seg_dir",
        type=str,
        default=CONFIG.paths.dynamic_seg_root,
        help="Root directory holding the dynamic segmentation (.npy) files",
    )
    parser.add_argument(
        "--static_seg_dir",
        type=str,
        default=CONFIG.paths.static_seg_root,
        help="Root directory holding the static segmentation (.npy) files",
    )

    boston_model_path = os.path.join(CONFIG.paths.runs_root, "boston", "finetune", "best_model.pt")
    singapore_model_path = os.path.join(
        CONFIG.paths.runs_root, "singapore", "finetune", "best_model.pt"
    )

    parser.add_argument(
        "--boston_data_dir",
        type=str,
        default=CONFIG.paths.boston_dataset_root,
        help="Directory holding the raw Boston BEV samples (.npz)",
    )
    parser.add_argument(
        "--boston_model_pred_dir",
        type=str,
        default=boston_model_path,
        help="Checkpoint of the main model trained on Boston",
    )
    parser.add_argument(
        "--boston_baseline_pred_dir",
        type=str,
        default=boston_model_path,
        help="Checkpoint of the Boston baseline model",
    )
    parser.add_argument(
        "--singapore_data_dir",
        type=str,
        default=CONFIG.paths.singapore_dataset_root,
        help="Directory holding the raw Singapore BEV samples (.npz)",
    )
    parser.add_argument(
        "--singapore_model_pred_dir",
        type=str,
        default=singapore_model_path,
        help="Checkpoint of the main model trained on Singapore",
    )
    parser.add_argument(
        "--singapore_baseline_pred_dir",
        type=str,
        default=singapore_model_path,
        help="Checkpoint of the Singapore baseline model",
    )
    parser.add_argument(
        "--output_good_dir",
        type=str,
        default=os.path.join(CONFIG.paths.evaluation_root, "good"),
        help="Directory for the figures where the main model wins",
    )
    parser.add_argument(
        "--output_bad_dir",
        type=str,
        default=os.path.join(CONFIG.paths.evaluation_root, "bad"),
        help="Directory for the figures where the baseline wins or ties",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument(
        "--workers", type=int, default=0, help="DataLoader num_workers, 0 is recommended"
    )
    parser.add_argument("--pin_memory", action="store_true", help="Whether to use pin_memory")

    args = parser.parse_args()

    print("--- Processing the Boston dataset ---")
    run_inference_and_visualize(
        args,
        args.boston_data_dir,
        args.dynamic_seg_dir,
        args.static_seg_dir,
        args.boston_model_pred_dir,
        args.boston_baseline_pred_dir,
        args.output_good_dir,
        args.output_bad_dir,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=args.pin_memory,
    )

    print("\n--- Processing the Singapore dataset ---")
    run_inference_and_visualize(
        args,
        args.singapore_data_dir,
        args.dynamic_seg_dir,
        args.static_seg_dir,
        args.singapore_model_pred_dir,
        args.singapore_baseline_pred_dir,
        args.output_good_dir,
        args.output_bad_dir,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=args.pin_memory,
    )

    print("\n--- All processing completed ---")
    print(f"Results where the main model wins: {os.path.abspath(args.output_good_dir)}")
    print(f"Results where the baseline wins: {os.path.abspath(args.output_bad_dir)}")
