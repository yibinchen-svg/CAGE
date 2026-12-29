"""Train the per-location deviation model that cleans up the VLM reference trajectories.

The Gemini collection pass that produces ``groups.pkl`` and ``result_groups.pkl``
is kept in ``collect_vlm_responses`` but is not run by default; this script
consumes those pickles, backfills any missing fields, fits one seq2seq model per
location and writes the predicted fields back into the sample ``.npz`` files.
"""

import concurrent.futures
import os
import pickle
import random
from collections import defaultdict
from pprint import pprint

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from nuscenes import NuScenes
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm

from src.common.config import load_config
from src.vlm.error_analysis import analyze_errors
from src.vlm.error_regression import fit_data
from src.vlm.gemini_client import GeminiClient
from src.vlm.backprojection import calculate_error

TEST_TIMES = 200000
MODE = 1
MAX_WORKERS = 16


class TrajectoryNormalizer:
    """Per-feature mean and standard deviation of the training trajectories."""

    def __init__(self, X_data, y_data):
        X_filtered = [np.array(seq) for seq in X_data if seq and len(seq) > 0]
        y_filtered = [np.array(seq) for seq in y_data if seq and len(seq) > 0]
        if not X_filtered or not y_filtered:
            raise ValueError("The training data used for normalization is empty or malformed.")
        X_flat = np.concatenate([seq[:, :] for seq in X_filtered], axis=0)
        y_flat = np.concatenate([seq[:, :] for seq in y_filtered], axis=0)
        self.mean_X = torch.tensor(np.mean(X_flat, axis=0), dtype=torch.float32)
        self.std_X = torch.tensor(np.std(X_flat, axis=0), dtype=torch.float32)
        self.mean_y = torch.tensor(np.mean(y_flat, axis=0), dtype=torch.float32)
        self.std_y = torch.tensor(np.std(y_flat, axis=0), dtype=torch.float32)
        self.std_X[self.std_X == 0], self.std_y[self.std_y == 0] = 1.0, 1.0

    def normalize_X(self, data):
        return (data - self.mean_X) / self.std_X

    def normalize_y(self, data):
        return (data - self.mean_y) / self.std_y

    def denormalize_y(self, data):
        return (data * self.std_y) + self.mean_y

    def save(self, path='normalization_stats.npz'):
        np.savez(
            path,
            mean_X=self.mean_X.numpy(),
            std_X=self.std_X.numpy(),
            mean_y=self.mean_y.numpy(),
            std_y=self.std_y.numpy(),
        )
        print(f"Normalization stats saved to {path}")


class BEVDeviationDataset(Dataset):
    """Fixed-length trajectory tensors built from the per-frame VLM records.

    The third column of every record is the frame index, which places the record
    in the padded sequence; an empty target list yields zero targets of length 0.
    """

    def __init__(self, X_true, y_biased, normalizer, seq_len=9, feature_dim=3, padding_value=0.0):
        self.normalizer, self.seq_len = normalizer, seq_len
        self.feature_dim, self.padding_value = feature_dim, padding_value
        self.X_true, self.X_lengths = self._process_sequences(X_true)
        if y_biased:
            self.y_biased, self.y_lengths = self._process_sequences(y_biased)
        else:
            self.y_biased = [
                torch.zeros(self.seq_len, self.feature_dim) for _ in range(len(X_true))
            ]
            self.y_lengths = torch.zeros(len(X_true), dtype=torch.int64)

    def _process_sequences(self, raw_data):
        processed_data, lengths = [], []
        for seq in raw_data:
            lengths.append(len(seq) if seq and len(seq) > 0 else 0)
            padded_seq = torch.full(
                (self.seq_len, self.feature_dim), self.padding_value, dtype=torch.float32
            )
            if seq and len(seq) > 0:
                seq_arr = np.array(seq)
                timestamps = seq_arr[:, 2].astype(int)
                valid_indices = (timestamps >= 0) & (timestamps < self.seq_len)
                padded_seq[timestamps[valid_indices]] = torch.tensor(
                    seq_arr[valid_indices, :], dtype=torch.float32
                )
            processed_data.append(padded_seq)
        return processed_data, torch.tensor(lengths, dtype=torch.int64)

    def __len__(self):
        return len(self.X_true)

    def __getitem__(self, idx):
        x_norm = self.normalizer.normalize_X(self.X_true[idx])
        y_norm = self.normalizer.normalize_y(self.y_biased[idx])
        return x_norm, y_norm, self.X_lengths[idx], self.y_lengths[idx]


def collate_fn(batch):
    src_list, trg_list, src_len_list, trg_len_list = zip(*batch)
    src_padded, trg_padded = torch.stack(src_list, 0), torch.stack(trg_list, 0)
    src_lens = torch.tensor(src_len_list, dtype=torch.int64)
    trg_lens = torch.tensor(trg_len_list, dtype=torch.int64)
    return src_padded, trg_padded, src_lens, trg_lens


class Encoder(nn.Module):
    """LSTM encoder over a padded trajectory, returning its final states."""

    def __init__(self, input_dim, hidden_dim, n_layers, dropout):
        super().__init__()
        self.rnn = nn.LSTM(input_dim, hidden_dim, n_layers, dropout=dropout, batch_first=True)

    def forward(self, src, src_lens):
        packed_src = pack_padded_sequence(
            src, src_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (hidden, cell) = self.rnn(packed_src)
        return hidden, cell


class Decoder(nn.Module):
    """Single-step LSTM decoder that regresses the next trajectory offset."""

    def __init__(self, output_dim, hidden_dim, n_layers, dropout):
        super().__init__()
        self.rnn = nn.LSTM(output_dim, hidden_dim, n_layers, dropout=dropout, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, input, hidden, cell):
        input = input.unsqueeze(1)
        output, (hidden, cell) = self.rnn(input, (hidden, cell))
        return self.fc_out(output.squeeze(1)), hidden, cell


class Seq2Seq(nn.Module):
    """Encoder-decoder pair unrolled over the target length with teacher forcing."""

    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder, self.decoder, self.device = encoder, decoder, device

    def forward(self, src, src_lens, trg, teacher_forcing_ratio=0.5):
        hidden, cell = self.encoder(src, src_lens)
        batch_size, trg_len = trg.shape[0], trg.shape[1]
        trg_output_dim = self.decoder.fc_out.out_features
        outputs = torch.zeros(batch_size, trg_len, trg_output_dim).to(self.device)
        input = torch.zeros(batch_size, trg_output_dim).to(self.device)
        for t in range(trg_len):
            output, hidden, cell = self.decoder(input, hidden, cell)
            outputs[:, t] = output
            teacher_force = random.random() < teacher_forcing_ratio
            input = trg[:, t] if teacher_force else output
        return outputs


def perform_single_training_run(train_dataloader, val_dataloader, params, device):
    """Run one training pass with early stopping and return the best state."""
    encoder = Encoder(
        params['INPUT_DIM'], int(params['HIDDEN_DIM']),
        int(params['N_LAYERS']), params['ENC_DROPOUT']
    ).to(device)
    decoder = Decoder(
        params['OUTPUT_DIM'], int(params['HIDDEN_DIM']),
        int(params['N_LAYERS']), params['DEC_DROPOUT']
    ).to(device)
    model = Seq2Seq(encoder, decoder, device).to(device)
    optimizer = optim.Adam(model.parameters(), lr=float(params['LEARNING_RATE']))
    criterion = nn.SmoothL1Loss(reduction='none')

    best_val_loss, best_model_state = float('inf'), None
    patience_counter = 0

    for epoch in range(params['EPOCHS']):
        model.train()
        for src, trg, src_lens, trg_lens in train_dataloader:
            src, trg = src.to(device), trg.to(device)
            optimizer.zero_grad()
            output = model(src, src_lens, trg)
            mask = (
                torch.arange(trg.shape[1]).expand(len(trg_lens), trg.shape[1])
                < trg_lens.unsqueeze(1)
            ).to(device)
            loss = (criterion(output, trg) * mask.unsqueeze(-1)).sum() / mask.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()

        model.eval()
        epoch_val_loss = 0
        with torch.no_grad():
            for src, trg, src_lens, trg_lens in val_dataloader:
                src, trg = src.to(device), trg.to(device)
                output = model(src, src_lens, trg, teacher_forcing_ratio=0)
                mask = (
                    torch.arange(trg.shape[1]).expand(len(trg_lens), trg.shape[1])
                    < trg_lens.unsqueeze(1)
                ).to(device)
                loss = (criterion(output, trg) * mask.unsqueeze(-1)).sum() / mask.sum()
                epoch_val_loss += loss.item()

        avg_val_loss = epoch_val_loss / len(val_dataloader) if len(val_dataloader) > 0 else 0

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= params['PATIENCE']:
                break

    return best_val_loss, best_model_state


def train_model_for_location(location, X_data, y_data):
    """Train the deviation model of one location, repeating the run to pick the best state."""
    print(f"\n{'='*20} Training Model for: {location.upper()} {'='*20}")

    if not X_data or not y_data:
        print(f"Error: the training data for {location.upper()} is empty, cannot train the model.")
        return None, None

    params = {
        'LEARNING_RATE': 0.001, 'HIDDEN_DIM': 256, 'INPUT_DIM': 3, 'OUTPUT_DIM': 3,
        'N_LAYERS': 2, 'ENC_DROPOUT': 0.5, 'DEC_DROPOUT': 0.5, 'BATCH_SIZE': 32,
        'EPOCHS': 100, 'PATIENCE': 10, 'NUM_RUNS': 200,
    }
    print("Using fixed hyperparameters for training:")
    shown = ['LEARNING_RATE', 'HIDDEN_DIM', 'NUM_RUNS', 'INPUT_DIM']
    pprint({k: v for k, v in params.items() if k in shown})

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    normalizer = TrajectoryNormalizer(X_data, y_data)
    normalizer.save(path=f'normalization_stats_{location}.npz')
    dataset = BEVDeviationDataset(X_true=X_data, y_biased=y_data, normalizer=normalizer)

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_dataloader = DataLoader(
        train_dataset, batch_size=params['BATCH_SIZE'], shuffle=True, collate_fn=collate_fn
    )
    val_dataloader = DataLoader(
        val_dataset, batch_size=params['BATCH_SIZE'], shuffle=False, collate_fn=collate_fn
    )

    print(f"\n--- Starting {params['NUM_RUNS']} Training Runs to Find Best Model ---")
    best_overall_val_loss = float('inf')
    best_overall_model_state = None

    for run in tqdm(range(params['NUM_RUNS']), desc=f"Training Runs for {location.upper()}"):
        run_loss, run_model_state = perform_single_training_run(
            train_dataloader, val_dataloader, params, device
        )
        if run_loss < best_overall_val_loss:
            best_overall_val_loss = run_loss
            best_overall_model_state = run_model_state
            tqdm.write(f"  --> New best model found in run {run + 1}! "
                       f"Val Loss: {best_overall_val_loss:.5f}")

    print("\n--- Multi-run Training Complete ---")
    print(f"Best overall validation loss found: {best_overall_val_loss:.5f}")

    final_encoder = Encoder(
        params['INPUT_DIM'], int(params['HIDDEN_DIM']),
        int(params['N_LAYERS']), params['ENC_DROPOUT']
    ).to(device)
    final_decoder = Decoder(
        params['OUTPUT_DIM'], int(params['HIDDEN_DIM']),
        int(params['N_LAYERS']), params['DEC_DROPOUT']
    ).to(device)
    final_model = Seq2Seq(final_encoder, final_decoder, device)
    final_model.load_state_dict(best_overall_model_state)

    encoder_path = f'best_deviation_encoder_{location}.pth'
    decoder_path = f'best_deviation_decoder_{location}.pth'
    torch.save(final_model.encoder.state_dict(), encoder_path)
    torch.save(final_model.decoder.state_dict(), decoder_path)
    print(f"Best overall models for {location.upper()} saved to {encoder_path} and {decoder_path}.")

    return final_model, normalizer


def predict_and_update_files(model, normalizer, scenes_to_update, file_lookup, location):
    """Predict the deviation for each scene and write the fields back into its ``.npz``."""
    print(f"\n--- Predicting trajectories and updating .npz files for {location.upper()} ---")
    if not scenes_to_update:
        print("No scenes to predict, skipping.")
        return

    device = model.device
    model.eval()

    X_data_to_predict = [scene['rea'] for scene in scenes_to_update]
    pred_dataset = BEVDeviationDataset(X_true=X_data_to_predict, y_biased=[], normalizer=normalizer)
    pred_dataloader = DataLoader(pred_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn)

    all_predictions_denorm = []
    with torch.no_grad():
        for src, _, src_lens, _ in pred_dataloader:
            src = src.to(device)
            dummy_trg = torch.zeros_like(src).to(device)
            output = model(src, src_lens, dummy_trg, teacher_forcing_ratio=0)
            output_denorm = normalizer.denormalize_y(output.cpu())
            for i in range(len(src_lens)):
                seq_len = src_lens[i].item()
                valid_prediction = output_denorm[i][:seq_len, :].numpy()
                all_predictions_denorm.append(valid_prediction)

    if len(all_predictions_denorm) != len(scenes_to_update):
        print(f"Error: number of predictions ({len(all_predictions_denorm)}) does not match the "
              f"number of scenes to update ({len(scenes_to_update)})!")
        return

    for i, scene in enumerate(
        tqdm(scenes_to_update, desc=f"Updating .npz files for {location.upper()}")
    ):
        id_str = scene['id']
        npz_path = file_lookup.get(id_str)
        if not npz_path or not os.path.exists(npz_path):
            print(f"Warning: no file path {npz_path} for id {id_str}, skipping the update.")
            continue
        try:
            with np.load(npz_path, allow_pickle=True) as data:
                existing_data = dict(data)
            existing_data['fake_loc'] = all_predictions_denorm[i]
            existing_data['ref_loc'] = np.array(scene['re'])
            existing_data['ref_size'] = scene['response'].get('size')
            np.savez_compressed(npz_path, **existing_data)
        except Exception as e:
            print(f"Error: updating file {npz_path} failed: {e}. Skipping this file.")
            continue

    print(f"Successfully predicted and updated {len(scenes_to_update)} .npz files "
          f"for {location.upper()}.")


def process_single_sample(id_str, key, file_lookup, config):
    """Query Gemini for one sample group and return its error records."""
    try:
        client = GeminiClient()
        sample_data_token, instance_token, _ = id_str.split('_')
        original_video = os.path.join(config.paths.pv_root, f"{sample_data_token}.mp4")
        modified_video = os.path.join(config.paths.modified_pv_root, f"{id_str}.mp4")
        npz_path = file_lookup[id_str]
        with np.load(npz_path, allow_pickle=True) as sample_npz:
            sample = dict(sample_npz)
        inputs_for_processor = {
            'ORIGINAL_VIDEO': original_video,
            'MODIFIED_VIDEO': modified_video,
            'LOCATION': sample['location'],
        }
        print('////////////')
        print(sample['location'])
        print('////////////')
        Ks = sample['Ks']
        depth_maps = sample['depth_maps']
        calibs = sample['calibs']
        target_infos = sample['target_infos']
        sample_data_tokens = sample['sample_data_tokens']
        response, token_info = client.get_response(mode=MODE, inputs=inputs_for_processor)
        error, rea, re = calculate_error(
            config, response, depth_maps, Ks, calibs, target_infos, sample_data_tokens
        )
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
        print(response)
        return key, result, token_info
    except Exception as e:
        print(f"Error processing {id_str}: {e}")
        return key, None, None


def collect_vlm_responses(config, max_samples=TEST_TIMES, max_workers=MAX_WORKERS):
    """Collect the Gemini answers for every sample group and store both pickles.

    This pass costs API tokens and is not called by default; the training flow
    reads the pickles it writes.
    """
    nuscenes = NuScenes(version=config.dataset.version, dataroot=config.dataset.root)

    all_tasks = []
    file_lookup = {}

    tokens = 0

    locations = ['sin', 'bos']
    weathers = ['normal', 'rain', 'dark', 'rain_dark']
    levels = ['h', 'm', 'l']
    group_keys = [
        f"{loc}_{weather}_{lvl}" for loc in locations for weather in weathers for lvl in levels
    ]
    groups = {key: [] for key in group_keys}

    dataset_roots = {
        'sin': config.paths.singapore_dataset_root,
        'bos': config.paths.boston_dataset_root,
    }

    print(f"Collecting tasks up to {max_samples} samples...")
    for prefix, dataset_root in dataset_roots.items():
        if len(all_tasks) >= max_samples:
            break
        if not os.path.isdir(dataset_root):
            continue

        all_files = [f for f in os.listdir(dataset_root) if f.endswith('.npz')]
        for filename in all_files:
            if len(all_tasks) >= max_samples:
                break

            parts = filename.split('_')
            if len(parts) != 5:
                continue

            sample_data_token, instance_token = parts[1], parts[2]

            appearance = int(parts[4].split('.')[0])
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

            all_tasks.append((id_key, key))
            file_lookup[id_key] = os.path.join(dataset_root, filename)
            groups[key].append(id_key)

    if not all_tasks:
        print("No tasks collected. Exiting.")
        return None

    print(f"Collected {len(all_tasks)} tasks. Starting parallel processing...")
    result_groups = defaultdict(list)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {
            executor.submit(process_single_sample, id_str, key, file_lookup, config): (id_str, key)
            for id_str, key in all_tasks
        }

        for future in tqdm(
            concurrent.futures.as_completed(future_to_task),
            total=len(all_tasks),
            desc="Processing Samples"
        ):
            key, result, token_info = future.result()
            if result:
                result_groups[key].append(result)

            if token_info:
                tokens += int(token_info['total_tokens'])

    print("Processing complete. Analyzing and saving results...")

    os.makedirs(os.path.dirname(config.paths.groups_path), exist_ok=True)
    with open(config.paths.groups_path, 'wb') as f:
        pickle.dump(groups, f)

    os.makedirs(os.path.dirname(config.paths.result_groups_path), exist_ok=True)
    with open(config.paths.result_groups_path, 'wb') as f:
        pickle.dump(dict(result_groups), f)

    print(tokens)
    return result_groups


if __name__ == '__main__':
    config = load_config()

    SEED = config.training.seed
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True

    groups_path = config.paths.groups_path
    result_groups_path = config.paths.result_groups_path

    print(f"Loading 'groups' from {groups_path}...")
    with open(groups_path, 'rb') as f:
        groups = pickle.load(f)
    print("Loaded.")

    print(f"Loading 'result_groups' from {result_groups_path}...")
    with open(result_groups_path, 'rb') as f:
        loaded_result_groups_dict = pickle.load(f)
        result_groups = defaultdict(list, loaded_result_groups_dict)
    print("Loaded.")

    print("\nRebuilding the file path lookup file_lookup...")
    file_lookup = {}
    dataset_roots = {
        'sin': config.paths.singapore_dataset_root,
        'bos': config.paths.boston_dataset_root,
    }

    for prefix, dataset_root in dataset_roots.items():
        if not os.path.isdir(dataset_root):
            print(f"Warning: directory does not exist, skipping: {dataset_root}")
            continue
        for filename in tqdm(os.listdir(dataset_root), desc=f"Scanning {prefix}"):
            if filename.endswith('.npz'):
                parts = filename.replace('.npz', '').split('_')
                if len(parts) == 5:
                    sample_data_token, instance_token, appearance = parts[1], parts[2], parts[4]
                    id_str = f"{sample_data_token}_{instance_token}_{appearance}"
                    file_lookup[id_str] = os.path.join(dataset_root, filename)

    print("\nMaking sure the rea, re and error fields exist...")
    for records in tqdm(result_groups.values(), desc="Validating data fields"):
        for scene in records:
            if 'rea' not in scene or 're' not in scene or 'error' not in scene:
                id_str = scene['id']
                response = scene['response']
                npz_path = file_lookup.get(id_str)
                if not npz_path:
                    continue
                with np.load(npz_path, allow_pickle=True) as sample_npz:
                    sample = dict(sample_npz)
                error, rea, re = calculate_error(
                    config,
                    response,
                    sample.get('depth_maps'),
                    sample.get('Ks'),
                    sample.get('calibs'),
                    sample.get('target_infos'),
                    sample.get('sample_data_tokens'),
                )
                scene['rea'] = rea
                scene['re'] = re
                scene['error'] = error

    training_data = {
        'sin': {'X': [], 'y': []},
        'bos': {'X': [], 'y': []}
    }
    prediction_scenes = {
        'sin': [],
        'bos': []
    }
    all_errors_for_fit = []
    all_reas_for_fit = []

    print("\nSplitting the training data (normal_h) from the prediction data "
          "(appearance 7, 8, 9)...")
    for key, records in result_groups.items():
        if not records:
            continue

        if key.endswith('_normal_h'):
            all_errors_for_fit.extend([r['error'] for r in records])
            all_reas_for_fit.extend([r['rea'] for r in records])

        if key == 'sin_normal_h':
            for record in records:
                training_data['sin']['X'].append(record['rea'])
                training_data['sin']['y'].append(record['re'])
        elif key == 'bos_normal_h':
            for record in records:
                training_data['bos']['X'].append(record['rea'])
                training_data['bos']['y'].append(record['re'])

        location_prefix = key.split('_')[0]
        if location_prefix in ['sin', 'bos']:
            for record in records:
                try:
                    appearance = int(record['id'].split('_')[-1])
                    if appearance in [7, 8, 9]:
                        prediction_scenes[location_prefix].append(record)
                except (ValueError, IndexError):
                    continue

    pprint(f"Number of 'sin' samples used for training: {len(training_data['sin']['X'])}")
    pprint(f"Number of 'bos' samples used for training: {len(training_data['bos']['X'])}")
    pprint(f"Number of 'sin' samples to predict (appearance 7, 8, 9): "
           f"{len(prediction_scenes['sin'])}")
    pprint(f"Number of 'bos' samples to predict (appearance 7, 8, 9): "
           f"{len(prediction_scenes['bos'])}")

    for location in ['sin', 'bos']:
        trained_model, normalizer = train_model_for_location(
            location,
            training_data[location]['X'],
            training_data[location]['y']
        )

        if trained_model and normalizer:
            predict_and_update_files(
                trained_model,
                normalizer,
                prediction_scenes[location],
                file_lookup,
                location
            )

    print("\nUpdate flow complete.")
    print("The original .npz files now hold the predicted fields (fake_loc, ref_loc, ref_size).")

    print("\n--- Running the final analysis ---")
    analysis_groups = {}
    for key, records in result_groups.items():
        if not records:
            continue
        group_errors = [record['error'] for record in records]
        analysis_groups[key] = analyze_errors(group_errors)

    if all_reas_for_fit and all_errors_for_fit:
        fit_data(all_reas_for_fit, all_errors_for_fit)

    pprint(analysis_groups)
    print("Script finished.")
