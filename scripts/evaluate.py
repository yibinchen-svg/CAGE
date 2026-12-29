import argparse
import os
import warnings

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from nuscenes import NuScenes
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.common.bev_geometry import (
    darken_color,
    draw_rotated_box,
    rotated_box_mask,
)
from src.common.collate import collate_batch
from src.common.config import load_config
from src.common.dataset_stats import load_or_compute_stats
from src.common.trajectories import ade_fde, extract_best_trajectory
from src.models.dataset import StructuredVideoObjectDataset
from src.models.refinement_network import build_model

CONFIG = load_config()
MAP_EXTENTS_METERS = CONFIG.bev.extents
MAP_RESOLUTION = CONFIG.bev.resolution

DRAW_ORDER = [11, 14, 13, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
CLASSES_COLOR = {
    **{index: [0, 0, 255] for index in [0, 1, 2, 3, 4]},
    **{index: [0, 255, 0] for index in [5, 6, 7]},
    **{index: [255, 0, 0] for index in [8, 9]},
    11: [100, 100, 100],
    12: [150, 100, 0],
    13: [0, 100, 150],
    14: [100, 0, 150],
}
CENTERLINE_COLOR = [255, 255, 255]
TRAJ_COLOR = (0, 215, 255)
SIZE_NOISE_STD_FRAC = 0.05
BRIGHT_BIT = 10
# ADE differences are categorised into these bins, in metres.
ADE_BINS = [-float("inf"), -8, -4, -2, 2, 4, 8, float("inf")]
ADE_BINS_LABELS = [
    "less_than_-8m",
    "-8m_to_-4m",
    "-4m_to_-2m",
    "-2m_to_2m",
    "2m_to_4m",
    "4m_to_8m",
    "greater_than_8m",
]


def plot_performance_histograms(ade_data, output_dir, run_tag):
    """Histogram of the per-sample ADE difference between baseline and model."""
    if len(ade_data) == 0:
        warnings.warn("Warning: No ADE data to plot.")
    ade_diff = np.array(ade_data)
    plt.figure(figsize=(8, 5))
    diff_hist_bins = np.array([-10, -5, -2, 0, 2, 5, 10])
    plt.hist(ade_diff, bins=diff_hist_bins, edgecolor="black", alpha=0.7, color="skyblue")
    plt.axvline(x=0, color="r", linestyle="--")
    plt.title(f"ADE Difference Distribution ({run_tag})")
    plt.xlabel("Baseline ADE - Model ADE (meters)")
    plt.ylabel("Count")
    plt.grid(axis="y", alpha=0.5)
    os.makedirs(output_dir, exist_ok=True)
    plot_path = os.path.join(output_dir, f"ade_distribution_{run_tag}.png")
    plt.savefig(plot_path)
    plt.close()


def categorize_fde_diffs(ade_diffs):
    """Bin ADE differences (baseline minus model) into the ADE_BINS categories."""
    ade_diffs = np.array(ade_diffs)
    ade_categories = pd.cut(
        ade_diffs, bins=ADE_BINS, labels=ADE_BINS_LABELS, right=False, include_lowest=True
    )
    return ade_categories


def print_final_fde_stats(ade_categories, output_base_dir, run_tag):
    counts = pd.Series(ade_categories).value_counts().sort_index()
    print(f"\n--- ADE Difference Categorization Stats for {run_tag} ---")
    print(counts.to_string())
    print("------------------------------------------")


def collate_with_filenames(batch):
    """Collate that keeps the sample file names, needed to re-open the sources."""
    return collate_batch(batch, with_filenames=True)


def _setup_output_dirs(output_base_dir, run_tag):
    output_dirs = {}
    full_output_dir = os.path.join(output_base_dir, run_tag)
    for label in ADE_BINS_LABELS:
        output_dirs[label] = os.path.join(full_output_dir, label)
        os.makedirs(output_dirs[label], exist_ok=True)
    return output_dirs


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


def encode_binary_labels_from_masks(masks15):
    """Pack 15 binary channels into one bit-per-class label image."""
    channels, height, width = masks15.shape
    labels = np.zeros((height, width), dtype=np.uint32)
    for index in range(channels):
        labels |= masks15[index].astype(bool).astype(np.uint32) << index
    return labels


def render_15ch_visual(obj_labels, map_labels, centerline_img, erase_vehicle_mask=None):
    """Colour image of the 15 BEV channels, optionally with the target erased."""
    masks15 = np.concatenate([obj_labels, map_labels], axis=0)

    obj = obj_labels.copy()
    if erase_vehicle_mask is not None:
        for channel in range(0, 5):
            obj[channel][erase_vehicle_mask.astype(bool)] = 0
        masks15 = np.concatenate([obj, map_labels], axis=0)

    labels = encode_binary_labels_from_masks(masks15)
    height, width = labels.shape
    vis = np.zeros((height, width, 3), dtype=np.uint8)

    bright_area_mask = (labels & (1 << BRIGHT_BIT)) > 0

    for class_id in DRAW_ORDER:
        if class_id not in CLASSES_COLOR:
            continue
        obj_mask = (labels & (1 << class_id)) > 0
        if not np.any(obj_mask):
            continue
        bright_color = CLASSES_COLOR[class_id]
        dark_color = darken_color(bright_color, 0.5)
        bright_part = obj_mask & bright_area_mask
        dark_part = obj_mask & (~bright_area_mask)
        vis[dark_part] = dark_color
        vis[bright_part] = bright_color

    if centerline_img is not None:
        cl_mask = centerline_img > 0
        vis[cl_mask] = CENTERLINE_COLOR
    return vis


def compute_erase_mask_from_gt(obj_labels, target_info):
    """Mask of the target vehicle, erased from the background of the prediction rows."""
    center_m = np.asarray(target_info.get("center", [0.0, 0.0]), dtype=np.float64).ravel()[:2]
    yaw = float(_first_scalar(target_info.get("yaw", 0.0)))
    size_m = np.asarray(target_info.get("size", [4.0, 1.8]), dtype=np.float32).ravel()[:2]
    map_shape = (obj_labels.shape[1], obj_labels.shape[2])
    return rotated_box_mask(center_m, size_m, yaw, map_shape, MAP_EXTENTS_METERS, MAP_RESOLUTION)


def _noisy_sizes(gt_size, num_steps, std_frac, rng):
    gt_size = np.asarray(gt_size, dtype=np.float32).ravel()[:2]
    if gt_size.shape[0] < 2:
        gt_size = np.array([4.0, 1.8], dtype=np.float32)
    noise = rng.normal(0.0, std_frac, size=(num_steps, 2)).astype(np.float32)
    sizes = gt_size[None, :] * (1.0 + noise)
    sizes[:, 0] = np.clip(sizes[:, 0], 2.0, 10.0)
    sizes[:, 1] = np.clip(sizes[:, 1], 1.0, 4.0)
    return sizes


def load_centerline(centerline_root, token):
    path = os.path.join(centerline_root, f"{token}.png")
    if not os.path.exists(path):
        return None
    try:
        return np.array(Image.open(path).convert("I"))
    except Exception:
        return None


def create_comparison_image(
    raw_frames,
    row1_imgs,
    row23_imgs,
    gt_infos,
    model_pred,
    baseline_pred,
    size_noise_std_frac=SIZE_NOISE_STD_FRAC,
):
    """Stack raw frames, GT mask, baseline and model predictions into one image."""
    num_frames = len(row1_imgs)
    if num_frames == 0:
        return None, (0, 0), (0, 0)

    height, width = row1_imgs[0].shape[:2]

    def _get_pos(obj):
        key = "pos" if "pos" in obj else "center"
        return np.asarray(obj[key], dtype=np.float32).ravel()[:2]

    gt_infos_list = _as_list(gt_infos)
    gt_traj_pos = np.array([_get_pos(info) for info in gt_infos_list], dtype=np.float32)

    model_ade, model_fde = ade_fde(
        gt_traj_pos, np.asarray(model_pred["pred_pos_sequence"], dtype=np.float32)
    )
    base_ade, base_fde = ade_fde(
        gt_traj_pos, np.asarray(baseline_pred["pred_pos_sequence"], dtype=np.float32)
    )

    gt_size = np.asarray(gt_infos_list[-1].get("size", [4.0, 1.8]), dtype=np.float32).ravel()[:2]

    model_traj_yaw = np.asarray(model_pred["pred_yaw_sequence"], dtype=np.float32).reshape(-1)
    baseline_traj_yaw = np.asarray(baseline_pred["pred_yaw_sequence"], dtype=np.float32).reshape(-1)

    model_traj_pos = np.asarray(model_pred["pred_pos_sequence"], dtype=np.float32)
    baseline_traj_pos = np.asarray(baseline_pred["pred_pos_sequence"], dtype=np.float32)

    seed = int(abs(np.sum(gt_traj_pos) * 1000)) % (2**32)
    rng = np.random.default_rng(seed)

    rows_frames = []

    # Row 0: raw camera frames, resized to the BEV tile size.
    raw_frames_resized = []
    for frame in raw_frames:
        frame_arr = np.asarray(frame)
        valid_size = frame_arr.ndim >= 2 and frame_arr.shape[0] > 0 and frame_arr.shape[1] > 0
        if not valid_size:
            frame_arr = np.zeros((height, width, 3), dtype=np.uint8)
        if frame_arr.ndim == 2:
            frame_arr = cv2.cvtColor(frame_arr, cv2.COLOR_GRAY2BGR)
        if valid_size:
            frame_resized = cv2.resize(frame_arr, (width, height), interpolation=cv2.INTER_LINEAR)
        else:
            frame_resized = np.zeros((height, width, 3), dtype=np.uint8)
        raw_frames_resized.append(frame_resized)
    rows_frames.append(raw_frames_resized)

    # Row 1: the GT mask as rendered.
    rows_frames.append([img.copy() for img in row1_imgs])

    # Rows 2 and 3: predicted trajectories over the erased background.
    sources = [
        (baseline_traj_pos, baseline_traj_yaw, "Baseline"),
        (model_traj_pos, model_traj_yaw, "Model"),
    ]
    for pos_traj, yaw_traj, _tag in sources:
        frames = []
        num_steps = min(num_frames, len(pos_traj), len(yaw_traj))
        size_seq = _noisy_sizes(gt_size, num_steps, size_noise_std_frac, rng)
        for step in range(num_steps):
            frame = row23_imgs[step].copy()
            draw_rotated_box(
                frame,
                pos_traj[step],
                size_seq[step],
                yaw_traj[step],
                TRAJ_COLOR,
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
    rows_stitched = []
    for row in rows_frames:
        stitched = cv2.hconcat([item for frame in row for item in (frame, col_spacer)][:-1])
        rows_stitched.append(stitched)

    row_spacer = np.ones((10, rows_stitched[0].shape[1], 3), dtype=np.uint8) * 255

    composite_list = [
        rows_stitched[0],
        row_spacer,
        rows_stitched[1],
        row_spacer,
        rows_stitched[2],
        row_spacer,
        rows_stitched[3],
    ]
    composite_img = cv2.vconcat(composite_list)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.4, height / 300.0)
    thick = 1 if height < 200 else 2

    total_height = composite_img.shape[0]
    padding_height = int(font_scale * 60)

    final_canvas = np.ones(
        (total_height + padding_height, composite_img.shape[1], 3), dtype=np.uint8
    )
    final_canvas[:total_height, :] = composite_img

    base_y = total_height + int(font_scale * 20)

    labels_and_metrics = [
        "Row 0: Raw Frames. Row 1: GT Mask.",
        f"Row 2 (Baseline) mADE: {base_ade:.2f}, mFDE: {base_fde:.2f}",
        f"Row 3 (Model) mADE: {model_ade:.2f}, mFDE: {model_fde:.2f}",
    ]

    cv2.putText(
        final_canvas,
        labels_and_metrics[0],
        (10, base_y),
        font,
        font_scale,
        (0, 0, 0),
        thick,
        cv2.LINE_AA,
    )
    cv2.putText(
        final_canvas,
        labels_and_metrics[1],
        (10, base_y + int(font_scale * 20)),
        font,
        font_scale,
        (0, 0, 0),
        thick,
        cv2.LINE_AA,
    )
    cv2.putText(
        final_canvas,
        labels_and_metrics[2],
        (10, base_y + int(font_scale * 40)),
        font,
        font_scale,
        (0, 0, 0),
        thick,
        cv2.LINE_AA,
    )

    return final_canvas, (model_ade, model_fde), (base_ade, base_fde)


def run_inference_and_visualize(
    args,
    original_data_dir,
    dynamic_seg_dir,
    static_seg_dir,
    centerline_dir,
    nusc_obj,
    model_path,
    baseline_path,
    output_good_dir,
    output_bad_dir,
    batch_size=8,
    num_workers=0,
    pin_memory=False,
):
    """Compare a model against a baseline and write the figures per ADE bin."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    data_loader = DataLoader(
        full_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_with_filenames,
        pin_memory=pin_memory,
    )

    model_ade_list, baseline_ade_list = [], []

    run_tag = os.path.basename(os.path.dirname(model_path))
    output_dirs = _setup_output_dirs(output_good_dir, run_tag)

    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Inferencing and visualizing"):
            if batch is None:
                continue
            bev_frames, input_size, input_location, targets, mask, filenames = batch
            bev_frames = bev_frames.to(device)
            input_size = input_size.to(device)
            input_location = input_location.to(device)
            mask = mask.to(device)

            model_outputs = model(bev_frames, input_size, input_location, location_mask=mask)
            baseline_outputs = baseline_model(
                bev_frames, input_size, input_location, location_mask=mask
            )

            seq_lengths = mask.sum(dim=1).cpu().numpy()
            model_preds = extract_best_trajectory(model_outputs, seq_lengths)
            baseline_preds = extract_best_trajectory(baseline_outputs, seq_lengths)

            for index, filename in enumerate(filenames):
                try:
                    npz_path = os.path.join(original_data_dir, filename)
                    original_data = np.load(npz_path, allow_pickle=True)

                    raw_frames_list = _as_list(original_data.get("frames", []))
                    sample_data_tokens = _as_list(original_data.get("sample_data_tokens"))
                    tinfos_list = _as_list(original_data["target_infos"])
                    if not sample_data_tokens or not tinfos_list:
                        continue

                    # Row 0 prefers the frames stored in the sample, and falls
                    # back to the raw nuScenes images.
                    raw_frames = raw_frames_list
                    if not raw_frames:
                        raw_frames = []
                        for token in sample_data_tokens:
                            path = nusc_obj.get_sample_data_path(token)
                            frame = cv2.imread(path)
                            if frame is not None and frame.size > 0:
                                raw_frames.append(frame)
                            else:
                                raw_frames.append(np.zeros((900, 1600, 3), dtype=np.uint8))

                    row1_imgs, row23_imgs = [], []
                    for frame_idx, token in enumerate(sample_data_tokens):
                        obj_labels = np.load(os.path.join(dynamic_seg_dir, token + ".npy"))
                        map_labels = np.load(os.path.join(static_seg_dir, token + ".npy"))
                        centerline_img = load_centerline(centerline_dir, token)

                        img_row1 = render_15ch_visual(
                            obj_labels, map_labels, centerline_img, erase_vehicle_mask=None
                        )
                        row1_imgs.append(img_row1)

                        erase_mask = compute_erase_mask_from_gt(obj_labels, tinfos_list[frame_idx])
                        img_row23 = render_15ch_visual(
                            obj_labels, map_labels, centerline_img, erase_vehicle_mask=erase_mask
                        )
                        row23_imgs.append(img_row23)

                    if not row1_imgs:
                        continue

                    composite_img, model_metrics, baseline_metrics = create_comparison_image(
                        raw_frames, row1_imgs, row23_imgs, tinfos_list, model_preds[index],
                        baseline_preds[index],
                    )
                    if composite_img is None:
                        continue

                    model_ade, baseline_ade = float(model_metrics[0]), float(baseline_metrics[0])
                    model_ade_list.append(model_ade)
                    baseline_ade_list.append(baseline_ade)

                    ade_diff = baseline_ade - model_ade
                    ade_categories = categorize_fde_diffs([ade_diff])
                    category_label = ade_categories[0]

                    out_dir = output_dirs[category_label]

                    fname = filename.replace(
                        ".npz", f"_mADE_{model_ade:.2f}_vs_{baseline_ade:.2f}.png"
                    )
                    output_path = os.path.join(out_dir, fname)
                    cv2.imwrite(output_path, composite_img)

                except Exception as error:
                    print(f"\nError processing file '{filename}': {error}")

    if len(model_ade_list) > 0:
        ade_diffs = np.array(baseline_ade_list) - np.array(model_ade_list)
        output_plot_dir = os.path.join(output_good_dir, run_tag, "analysis")
        plot_performance_histograms(ade_diffs, output_plot_dir, "Overall")

        final_categories = categorize_fde_diffs(ade_diffs)
        print_final_fde_stats(final_categories, output_good_dir, run_tag)


def main():
    """Run the comparison for Boston and Singapore and plot the ADE statistics."""
    parser = argparse.ArgumentParser(
        description="BEV comparison figures: row 0 raw frames, row 1 mask, rows 2/3 predictions"
    )

    try:
        nusc_obj = NuScenes(version=CONFIG.dataset.version, dataroot=CONFIG.dataset.root)
    except Exception as error:
        print(
            "FATAL ERROR: Could not initialize NuScenes library. Check dataset.root and "
            f"dataset.version. Error: {error}"
        )
        return

    parser.add_argument("--dynamic_seg_dir", type=str, default=CONFIG.paths.dynamic_seg_root)
    parser.add_argument("--static_seg_dir", type=str, default=CONFIG.paths.static_seg_root)
    parser.add_argument("--centerline_dir", type=str, default=CONFIG.paths.centerline_root)

    parser.add_argument("--boston_data_dir", type=str, default=CONFIG.paths.boston_dataset_root)
    parser.add_argument(
        "--singapore_data_dir", type=str, default=CONFIG.paths.singapore_dataset_root
    )

    boston_model_path = os.path.join(CONFIG.paths.runs_root, "boston", "finetune", "best_model.pt")
    singapore_model_path = os.path.join(
        CONFIG.paths.runs_root, "singapore", "finetune", "best_model.pt"
    )
    parser.add_argument("--boston_model_pred_dir", type=str, default=boston_model_path)
    parser.add_argument("--boston_baseline_pred_dir", type=str, default=boston_model_path)
    parser.add_argument("--singapore_model_pred_dir", type=str, default=singapore_model_path)
    parser.add_argument("--singapore_baseline_pred_dir", type=str, default=singapore_model_path)

    parser.add_argument(
        "--output_good_dir",
        type=str,
        default=os.path.join(CONFIG.paths.evaluation_root, "ade_categorized"),
    )
    parser.add_argument(
        "--output_bad_dir",
        type=str,
        default=os.path.join(CONFIG.paths.evaluation_root, "ade_categorized_bad"),
    )

    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--pin_memory", action="store_true")
    # Accepted for compatibility; the figures keep using the module default.
    parser.add_argument("--size_noise_std_frac", type=float, default=SIZE_NOISE_STD_FRAC)

    args = parser.parse_args()

    run_inference_and_visualize(
        args,
        args.boston_data_dir,
        args.dynamic_seg_dir,
        args.static_seg_dir,
        args.centerline_dir,
        nusc_obj,
        args.boston_model_pred_dir,
        args.boston_baseline_pred_dir,
        args.output_good_dir,
        args.output_bad_dir,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=args.pin_memory,
    )

    run_inference_and_visualize(
        args,
        args.singapore_data_dir,
        args.dynamic_seg_dir,
        args.static_seg_dir,
        args.centerline_dir,
        nusc_obj,
        args.singapore_model_pred_dir,
        args.singapore_baseline_pred_dir,
        args.output_good_dir,
        args.output_bad_dir,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=args.pin_memory,
    )

    print("\n--- All processing completed ---")


if __name__ == "__main__":
    main()
