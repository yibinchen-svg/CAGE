"""Batch collation for the trajectory dataset.

Samples hold variable-length sequences, so every field is padded to the longest
sequence in the batch and a validity mask is returned alongside.
"""

import torch
from torch.nn.utils.rnn import pad_sequence


def collate_batch(batch, with_filenames=False):
    """Pad a batch of samples into stacked tensors plus a validity mask.

    Samples that failed to load are dropped; an empty batch returns ``None`` so
    the caller can skip it. With ``with_filenames=True`` the sample file names
    are appended to the returned tuple, which the evaluation scripts use to
    re-open the source ``.npz`` files.
    """
    batch = [sample for sample in batch if sample is not None and sample[0] is not None]
    if not batch:
        return None

    if with_filenames:
        bev_frames, size_prompts, location_prompts, targets, filenames = zip(*batch)
    else:
        bev_frames, size_prompts, location_prompts, targets = zip(*batch)
        filenames = None

    prompt_lengths = [len(prompt) for prompt in location_prompts]
    padded_prompts = pad_sequence(location_prompts, batch_first=True, padding_value=0.0)

    padded_targets = {}
    if targets and targets[0]:
        for key in targets[0]:
            padded_targets[key] = pad_sequence(
                [target[key] for target in targets], batch_first=True, padding_value=0.0
            )

    if padded_targets and "pos" in padded_targets:
        max_len = max(padded_targets["pos"].shape[1], padded_prompts.shape[1])
    else:
        max_len = padded_prompts.shape[1]
    mask = torch.arange(max_len)[None, :] < torch.tensor(prompt_lengths)[:, None]

    collated = (torch.stack(bev_frames, 0), torch.stack(size_prompts, 0), padded_prompts, padded_targets, mask)
    if with_filenames:
        return collated + (filenames,)
    return collated
