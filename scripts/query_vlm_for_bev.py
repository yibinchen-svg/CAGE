"""Query Gemini on the BEV segmentation comparisons and store its answers.

Only the ``sin_normal_h`` and ``bos_normal_h`` groups are queried. The two halves
of each comparison image are split into frames, recoloured, sent to the model and
the reference trajectory and size are written back into the sample ``.npz``.
"""

import concurrent.futures
import os
import random
from collections import defaultdict

import cv2
import numpy as np
import torch
from nuscenes import NuScenes
from tqdm import tqdm

from src.common.config import load_config
from src.vlm.gemini_client import GeminiClient

TEST_TIMES = 160000
MODE = 1
MAX_WORKERS = 16

NUM_FRAMES = 9

# Colour definitions in BGR order. They are the single source of truth for the
# recolouring below; adjust a value here when a colour is not recognised.

# Bright base colours, mostly taken from the reference implementation.
COLOR_RED = [0, 0, 255]
COLOR_GREEN = [0, 255, 0]
COLOR_DEEP_BLUE = [255, 0, 0]
COLOR_GRAY = [100, 100, 100]   # target colour for purple
COLOR_BROWN = [0, 100, 150]    # target colour for light blue
COLOR_PURPLE = [100, 0, 150]   # colour to be replaced
# The light blue was read off the water area in the top-left corner of the
# images, so it is the value most likely to need tuning.
COLOR_LIGHT_BLUE = [255, 191, 0]

# Dark variants, obtained by halving the bright values.
DARK_RED = [0, 0, 127]
DARK_GREEN = [0, 127, 0]
DARK_DEEP_BLUE = [127, 0, 0]
DARK_PURPLE = [50, 0, 75]
DARK_LIGHT_BLUE = [127, 95, 0]

# Mapping from the original BGR colour to the target BGR colour.
COLOR_MAP = {
    # Restore the dark variants of the colours that keep their hue.
    tuple(DARK_RED): tuple(COLOR_RED),
    tuple(DARK_GREEN): tuple(COLOR_GREEN),
    tuple(DARK_DEEP_BLUE): tuple(COLOR_DEEP_BLUE),

    # Purple, bright or dark, becomes gray.
    tuple(COLOR_PURPLE): tuple(COLOR_GRAY),
    tuple(DARK_PURPLE): tuple(COLOR_GRAY),

    # Light blue, bright or dark, becomes brown.
    tuple(COLOR_LIGHT_BLUE): tuple(COLOR_BROWN),
    tuple(DARK_LIGHT_BLUE): tuple(COLOR_BROWN),
}


def process_image_in_memory(input_image_path, num_frames, color_map):
    """Recolour a comparison image and split its two panels into frame lists."""
    image = cv2.imread(input_image_path)
    if image is None:
        raise FileNotFoundError(f"Error: cannot read the image file '{input_image_path}'")

    processed_image = image.copy()

    print("Applying the colour conversion...")
    for old_color, new_color in color_map.items():
        mask = np.all(processed_image == old_color, axis=-1)
        if np.any(mask):
            print(f"  Converting colour: {old_color} -> {new_color}")
            processed_image[mask] = new_color
    print("Colour conversion done.")

    height, width, _ = processed_image.shape
    mid_point = width // 2

    left_panel = processed_image[:, :mid_point]
    right_panel = processed_image[:, mid_point:]

    # array_split keeps the frames balanced when the height is not divisible by num_frames.
    left_frames = np.array_split(left_panel, num_frames, axis=0)
    right_frames = np.array_split(right_panel, num_frames, axis=0)

    print(f"Image processed and split, {len(left_frames)} frames per side.")
    return left_frames, right_frames


def calculate_error(config, response, target_infos):
    """Compare the predicted BEV pixel locations with the ground-truth centres."""
    rea_list = []
    error_list = []
    re_list = []

    generated_locations = response['location']

    for i in range(len(generated_locations)):
        pred_u = int(generated_locations[i][0])
        pred_v = int(generated_locations[i][1])

        if pred_u < 0 or pred_v < 0:
            print('invalid prediction')
            continue

        if not (0 <= pred_v <= 196 and 0 <= pred_u <= 200):
            continue

        pred_bev_x = config.bev.extents[3] - pred_v * config.bev.resolution
        pred_bev_y = -config.bev.extents[0] - pred_u * config.bev.resolution

        x, y, _ = target_infos[i]['center']

        error_x = pred_bev_x - x
        error_y = pred_bev_y - y
        error_list.append([error_x, error_y])

        rea_list.append([x, y, i])
        re_list.append([pred_bev_x, pred_bev_y, i])

    return error_list, rea_list, re_list


def encode_frames_to_bytes(frames):
    """Encode every frame as a lossless PNG byte string."""
    encoded_frames = []
    for frame in frames:
        is_success, buffer = cv2.imencode(".png", frame)
        if is_success:
            encoded_frames.append(buffer.tobytes())
    return encoded_frames


def process_single_sample(id_str, key, file_lookup, config):
    """Query Gemini for one sample group and return its error records."""
    try:
        client = GeminiClient()
        sample_data_token, instance_token, _ = id_str.split('_')

        image_filename = f"{sample_data_token}{instance_token}.png"
        image_path = os.path.join(config.paths.visual_seg_comparison_root, image_filename)

        original_video_bytes, modified_video_bytes = process_image_in_memory(
            input_image_path=image_path,
            num_frames=NUM_FRAMES,
            color_map=COLOR_MAP
        )

        original_video = encode_frames_to_bytes(original_video_bytes)
        modified_video = encode_frames_to_bytes(modified_video_bytes)

        if not original_video or not modified_video:
            raise ValueError("Encoding the image frames into byte strings failed")

        npz_path = file_lookup[id_str]
        with np.load(npz_path, allow_pickle=True) as sample_npz:
            sample = dict(sample_npz)
        inputs_for_processor = {
            'ORIGINAL_VIDEO': original_video,
            'MODIFIED_VIDEO': modified_video,
            'LOCATION': sample['location'],
        }
        Ks = sample['Ks']
        calibs = sample['calibs']
        target_infos = sample['target_infos']
        sample_data_tokens = sample['sample_data_tokens']
        response, token_info = client.get_response(mode=MODE, inputs=inputs_for_processor)
        error, rea, re = calculate_error(config, response, target_infos)

        result = {
            'id': id_str,
            'response': response,
            'token_info': token_info,
            'error': error,
            'rea': rea,
            'location': response['location'],
            'ego_vehicle_state': response['ego_vehicle_state'],
            're': re,
        }

        return key, result, token_info
    except Exception as e:
        print(f"Error processing {id_str}: {e}")
        return key, None, None


if __name__ == '__main__':
    config = load_config()

    SEED = config.training.seed
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True

    print("Initializing heavy objects for data collection...")
    nuscenes = NuScenes(version=config.dataset.version, dataroot=config.dataset.root)

    all_tasks = []
    file_lookup = {}
    tokens = 0

    dataset_roots = {
        'sin': config.paths.singapore_dataset_root,
        'bos': config.paths.boston_dataset_root,
    }

    print(f"Collecting tasks for sin_normal_h and bos_normal_h (up to {TEST_TIMES} samples)...")
    for prefix, dataset_root in dataset_roots.items():
        if len(all_tasks) >= TEST_TIMES:
            break
        if not os.path.isdir(dataset_root):
            continue

        all_files = [f for f in os.listdir(dataset_root) if f.endswith('.npz')]
        for filename in tqdm(all_files, desc=f"Scanning raw files in {prefix}"):
            if len(all_tasks) >= TEST_TIMES:
                break

            parts = filename.split('_')
            if len(parts) != 5:
                continue

            sample_data_token, instance_token = parts[1], parts[2]

            appearance_str = parts[4].replace('.npz', '')
            if not appearance_str.isdigit():
                continue
            appearance = int(appearance_str)

            sample_data = nuscenes.get('sample_data', sample_data_token)
            sample = nuscenes.get('sample', sample_data['sample_token'])
            scene = nuscenes.get('scene', sample['scene_token'])
            id_key = f"{sample_data_token}_{instance_token}_{appearance}"
            desc = scene.get('description', '').lower()
            is_rain = 'rain' in desc
            is_dark = 'dark' in desc or 'night' in desc

            if appearance >= 8:
                level = 'h'
            elif appearance >= 4:
                level = 'm'
            elif appearance >= 0:
                level = 'l'
            else:
                continue

            if is_rain and is_dark:
                weather = 'rain_dark'
            elif is_rain:
                weather = 'rain'
            elif is_dark:
                weather = 'dark'
            else:
                weather = 'normal'
            key = f"{prefix}_{weather}_{level}"

            # Only the two selected groups are sent to Gemini.
            if key in ['sin_normal_h', 'bos_normal_h']:
                all_tasks.append((id_key, key))
                file_lookup[id_key] = os.path.join(dataset_root, filename)

    if not all_tasks:
        print("Error: no task matching 'sin_normal_h' or 'bos_normal_h' was collected, exiting.")
        exit()

    print(f"Collected {len(all_tasks)} tasks for Gemini. Starting parallel processing...")
    result_groups = defaultdict(list)
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {
            executor.submit(process_single_sample, id_str, key, file_lookup, config): (id_str, key)
            for id_str, key in all_tasks
        }
        for future in tqdm(
            concurrent.futures.as_completed(future_to_task),
            total=len(all_tasks),
            desc="Processing Samples with Gemini"
        ):
            key, result, token_info = future.result()
            if result:
                result_groups[key].append(result)
            if token_info:
                tokens += int(token_info['total_tokens'])

    print(f"Gemini processing complete. Total tokens used: {tokens}")

    print("\n--- Updating .npz files with Gemini results ---")

    update_count = 0
    for key, scenes in result_groups.items():
        for scene in tqdm(scenes, desc=f"Updating files for {key}"):
            id_str = scene['id']
            npz_path = file_lookup.get(id_str)

            if not npz_path or not os.path.exists(npz_path):
                print(f"Warning: no file path {npz_path} for id {id_str}, skipping the update.")
                continue

            try:
                with np.load(npz_path, allow_pickle=True) as data:
                    existing_data = dict(data)

                # ref_loc is the biased trajectory 're', ref_size comes from the Gemini response.
                ref_loc = scene.get('re')
                ref_size = scene.get('response', {}).get('size')

                if ref_loc is not None:
                    existing_data['ref_loc'] = np.array(ref_loc)
                if ref_size is not None:
                    existing_data['ref_size'] = np.array(ref_size)

                np.savez_compressed(npz_path, **existing_data)
                update_count += 1

            except Exception as e:
                print(f"Error: updating file {npz_path} failed: {e}. Skipping this file.")
                continue

    print(f"\nSuccessfully updated {update_count} .npz files with 'ref_loc' and 'ref_size'.")
    print("Script finished.")
