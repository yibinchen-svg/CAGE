"""Dataset over the patched ``.npz`` samples produced by the data-patching stage."""

import os

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

REQUIRED_KEYS = {
    "pretrain": ("bevs", "target_infos", "fake_loc"),
    "finetune": ("bevs", "target_infos", "ref_loc", "ref_size"),
    "eval": ("bevs", "target_infos", "ref_loc", "ref_size"),
}


class StructuredVideoObjectDataset(Dataset):
    """Reads one sample group (a short BEV sequence plus its target object).

    ``mode`` selects the prompt the model is conditioned on: ``pretrain`` uses
    the pseudo trajectory stored as ``fake_loc``, while ``finetune`` and
    ``eval`` use the reference trajectory ``ref_loc`` and size ``ref_size``.
    Files that cannot be read or lack the required keys are skipped, and a
    sample that fails to load yields ``None`` so the collate function can drop
    it.
    """

    def __init__(self, root_dir, config, mode="eval"):
        super().__init__()
        self.config = config
        self.mode = mode
        self.is_train = mode in ("pretrain", "finetune")

        stats = config.stats_data
        if isinstance(stats, str):
            stats = np.load(stats, allow_pickle=True).item()
        elif not isinstance(stats, dict):
            raise TypeError("config.stats_data must be a file path or a dict")

        self.size_mean = torch.tensor(np.array(stats["size_mean"])[:2], dtype=torch.float32)
        self.size_std = torch.tensor(np.array(stats["size_std"])[:2], dtype=torch.float32)

        self.file_list = self._collect_valid_files(root_dir, stats["file_list"])
        if not self.file_list:
            print(f"Warning: no valid '{mode}' samples found in {root_dir}")
        print(
            f"Mode '{mode}': {len(self.file_list)} usable samples out of "
            f"{len(stats['file_list'])} records"
        )

    def _collect_valid_files(self, root_dir, file_names):
        required = REQUIRED_KEYS.get(self.mode, REQUIRED_KEYS["eval"])
        valid_files = []
        for file_name in tqdm(file_names, desc=f"Validating '{self.mode}' files"):
            file_path = os.path.join(root_dir, file_name)
            try:
                with np.load(file_path, allow_pickle=True) as data:
                    if all(key in data.files for key in required):
                        valid_files.append(file_path)
            except Exception:
                continue
        return valid_files

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):
        file_path = self.file_list[index]
        try:
            data = np.load(file_path, allow_pickle=True)

            centers, yaws, sizes = [], [], []
            for target in data["target_infos"]:
                centers.append(target["center"])
                yaws.append([target["yaw"]])
                sizes.append(np.array(target["size"], dtype=np.float32)[:2])

            raw_sizes = torch.tensor(np.array(sizes), dtype=torch.float32)
            targets = {
                "pos": torch.tensor(centers, dtype=torch.float32),
                "yaw": torch.tensor(yaws, dtype=torch.float32),
                "size": (raw_sizes - self.size_mean) / self.size_std,
            }

            if self.mode == "pretrain":
                location_prompt = torch.tensor(data["fake_loc"], dtype=torch.float32)
                size_prompt = (raw_sizes.mean(dim=0) - self.size_mean) / self.size_std
            else:
                location_prompt = torch.tensor(data["ref_loc"], dtype=torch.float32)
                ref_size = torch.tensor(np.array(data["ref_size"], dtype=np.float32)[:2])
                size_prompt = (ref_size - self.size_mean) / self.size_std

            bev_frames = torch.tensor(data["bevs"], dtype=torch.float32)
            return bev_frames, size_prompt, location_prompt, targets

        except Exception:
            return None, None, None, None
