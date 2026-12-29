import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.common.collate import collate_batch
from src.common.config import load_config
from src.common.dataset_stats import load_or_compute_stats
from src.models.dataset import StructuredVideoObjectDataset
from src.models.losses import GMMLoss
from src.models.refinement_network import build_model


class DatasetConfig:
    """Configuration view for the dataset loader, which only reads ``stats_data``."""

    def __init__(self, stats_data):
        self.stats_data = stats_data


def compute_metrics_gmm(pred_outputs, gt_targets, mask):
    """Displacement, size and yaw errors of the most likely mode at each step."""
    with torch.no_grad():
        params = pred_outputs["pos_gmm_params"]
        pos_gt = gt_targets["pos"][..., :2]

        min_len = min(pos_gt.shape[1], params["mu_x"].shape[1])
        params = {key: value[:, :min_len] for key, value in params.items()}
        pos_gt = pos_gt[:, :min_len]
        mask_aligned = mask[:, :min_len].bool()

        pi = torch.softmax(params["pi_logits"], dim=-1)
        best_mode_indices = torch.argmax(pi, dim=-1)
        indices_for_gather = best_mode_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, -1, 2)
        mu_xy = torch.cat([params["mu_x"].unsqueeze(-1), params["mu_y"].unsqueeze(-1)], dim=-1)
        best_pos_pred = torch.gather(mu_xy, 2, indices_for_gather).squeeze(2)

        error = torch.norm(best_pos_pred - pos_gt, p=2, dim=-1)
        error_masked = error[mask_aligned]
        if error_masked.numel() == 0:
            return {"ade": 0, "fde": 0, "size": 0, "yaw_deg": 0}

        ade = error_masked.mean().item()

        seq_lengths = mask_aligned.sum(dim=1)
        fde_errors = [
            error[index, seq_lengths[index] - 1]
            for index in range(error.shape[0])
            if seq_lengths[index] > 0
        ]
        fde = torch.tensor(fde_errors).mean().item() if fde_errors else 0.0

        size_pred = pred_outputs["size"][:, :min_len]
        size_gt = gt_targets["size"][:, :min_len, :2]
        size_mask = mask_aligned.unsqueeze(-1).expand_as(size_pred)
        size_error = torch.nn.functional.l1_loss(size_pred[size_mask], size_gt[size_mask]).item()

        # The heading follows the mode selected for the whole sequence, as at inference.
        full_pi = torch.softmax(pred_outputs["pos_gmm_params"]["pi_logits"], dim=-1)
        sequence_modes = torch.argmax(full_pi.mean(dim=1), dim=-1)
        heading = pred_outputs["heading"][:, :min_len]
        heading_index = sequence_modes.view(-1, 1, 1, 1).expand(-1, min_len, 1, 2)
        best_heading = torch.gather(heading, 2, heading_index).squeeze(2)

        yaw_pred = torch.atan2(best_heading[..., 0], best_heading[..., 1])
        yaw_gt = gt_targets["yaw"][:, :min_len, 0]
        yaw_diff = yaw_pred - yaw_gt
        yaw_diff_wrapped = torch.atan2(torch.sin(yaw_diff), torch.cos(yaw_diff))
        yaw_error_deg = torch.rad2deg(torch.abs(yaw_diff_wrapped)[mask_aligned]).mean().item()

        return {"ade": ade, "fde": fde, "size": size_error, "yaw_deg": yaw_error_deg}


def save_loss_log(log_data, file_path):
    with open(file_path, "w") as handle:
        json.dump(log_data, handle, indent=4)


def plot_loss_log(log_data, save_path, stage_name):
    """Three-panel figure of the loss, displacement and size/yaw curves."""
    num_epochs = len(log_data["train_total"])
    if num_epochs == 0:
        return
    epochs = range(1, num_epochs + 1)

    plt.figure(figsize=(18, 5))
    plt.suptitle(f"Training Metrics for {stage_name}", fontsize=16)

    plt.subplot(1, 3, 1)
    plt.plot(epochs, log_data["train_total"], "b-o", label="Train Total Loss")
    plt.plot(epochs, log_data["val_total"], "r-o", label="Validation Total Loss")
    plt.title("Total Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 3, 2)
    plt.plot(epochs, log_data["val_ade"], "g-o", label="Validation ADE")
    plt.plot(epochs, log_data["val_fde"], "m-o", label="Validation FDE")
    plt.title("Displacement Errors")
    plt.xlabel("Epoch")
    plt.ylabel("Error (meters)")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 3, 3)
    plt.plot(epochs, log_data["val_size"], "c-o", label="Validation Size Error")
    plt.plot(epochs, log_data["val_yaw_deg"], "y-o", label="Validation Yaw Error (deg)")
    plt.title("Size and Yaw Errors")
    plt.xlabel("Epoch")
    plt.ylabel("Error")
    plt.legend()
    plt.grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path)
    plt.close()
    print(f"Saved loss plot: {save_path}")


def run_training_stage(args, stage_mode, dataset_name, data_root, initial_weights_path=None):
    """Train one stage and return the path of the best checkpoint it produced."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage_output_dir = os.path.join(args.output_dir, dataset_name, stage_mode)
    os.makedirs(stage_output_dir, exist_ok=True)
    print(
        f"\n{'=' * 30}\nStage start: '{stage_mode}' / dataset: '{dataset_name}'\n{'=' * 30}"
    )

    dataset_config = DatasetConfig(load_or_compute_stats(data_root))
    lr = args.pretrain_lr if stage_mode == "pretrain" else args.finetune_lr
    epochs = args.pretrain_epochs if stage_mode == "pretrain" else args.finetune_epochs
    early_stopping_patience = 10 if stage_mode == "pretrain" else 20
    print(f"Early stopping patience set to {early_stopping_patience}.")

    base_dataset = StructuredVideoObjectDataset(
        root_dir=data_root, config=dataset_config, mode=stage_mode
    )
    dataset_size = len(base_dataset)
    indices = list(range(dataset_size))
    split = int(np.floor(args.validation_split * dataset_size))
    np.random.shuffle(indices)
    train_indices, val_indices = indices[split:], indices[:split]
    train_dataset = Subset(base_dataset, train_indices)
    val_dataset = Subset(base_dataset, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_batch,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_batch,
        pin_memory=True,
    )

    print(
        f"Stage '{stage_mode}': {len(train_dataset)} training samples, "
        f"{len(val_dataset)} validation samples"
    )

    # The hyper-parameters are the ones the experiments were run with; lower
    # hidden_dim inside build_model if a smaller model is needed to fit memory.
    model = build_model().to(device)
    loss_fn = GMMLoss().to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)

    if initial_weights_path and os.path.exists(initial_weights_path):
        print(f"Loading initial weights: {initial_weights_path}")
        model.load_state_dict(torch.load(initial_weights_path, map_location=device))

    best_val_loss = float("inf")
    epochs_no_improve = 0
    log_data = {
        key: []
        for key in ["train_total", "val_total", "val_ade", "val_fde", "val_size", "val_yaw_deg"]
    }

    for epoch in range(epochs):
        model.train()
        train_loss_total = 0.0
        train_batches_processed = 0
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs} [Train]")
        for batch in train_pbar:
            try:
                if batch is None:
                    continue
                bev_frames, input_size, input_location, targets, mask = batch
                bev_frames = bev_frames.to(device)
                input_size = input_size.to(device)
                input_location = input_location.to(device)
                mask = mask.to(device)
                for key in targets:
                    targets[key] = targets[key].to(device)

                optimizer.zero_grad()
                outputs = model(bev_frames, input_size, input_location, location_mask=mask)
                loss = loss_fn(outputs, targets, mask)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                train_loss_total += loss.item()
                train_batches_processed += 1
                train_pbar.set_postfix({"Loss": loss.item()})
            except RuntimeError as error:
                if "out of memory" in str(error):
                    print(
                        "\nWarning: CUDA out of memory, skipping this batch. "
                        "Consider a smaller batch size."
                    )
                    torch.cuda.empty_cache()
                else:
                    print(f"\nWarning: error during training, skipping this batch. Error: {error}")
                continue

        model.eval()
        val_metrics = {key: 0.0 for key in log_data if key.startswith("val")}
        val_batches_processed = 0
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{epochs} [Val]")
        with torch.no_grad():
            for batch in val_pbar:
                try:
                    if batch is None:
                        continue
                    bev_frames, input_size, input_location, targets, mask = batch
                    bev_frames = bev_frames.to(device)
                    input_size = input_size.to(device)
                    input_location = input_location.to(device)
                    mask = mask.to(device)
                    for key in targets:
                        targets[key] = targets[key].to(device)

                    outputs = model(bev_frames, input_size, input_location, location_mask=mask)
                    loss = loss_fn(outputs, targets, mask)
                    metrics = compute_metrics_gmm(outputs, targets, mask)

                    val_metrics["val_total"] += loss.item()
                    for key, value in metrics.items():
                        if f"val_{key}" in val_metrics:
                            val_metrics[f"val_{key}"] += value
                    val_batches_processed += 1
                    val_pbar.set_postfix({"Loss": loss.item(), "ADE": metrics["ade"]})
                except RuntimeError as error:
                    print(
                        f"\nWarning: error during validation, skipping this batch. Error: {error}"
                    )
                    continue

        log_data["train_total"].append(
            train_loss_total / train_batches_processed if train_batches_processed > 0 else 0
        )
        for key, total_value in val_metrics.items():
            log_data[key].append(
                total_value / val_batches_processed if val_batches_processed > 0 else 0
            )

        current_val_loss = log_data["val_total"][-1]
        print(
            f"\n[Epoch {epoch + 1:02d}] Val Loss: {current_val_loss:.4f} | "
            f"Val ADE: {log_data['val_ade'][-1]:.4f} | Val FDE: {log_data['val_fde'][-1]:.4f}"
        )

        # CosineAnnealingLR counts epochs, so it is stepped once per epoch.
        scheduler.step()

        log_path = os.path.join(stage_output_dir, "train_log.json")
        plot_path = os.path.join(stage_output_dir, "loss_plot.png")
        save_loss_log(log_data, log_path)
        plot_loss_log(log_data, plot_path, f"{dataset_name}-{stage_mode}")

        if current_val_loss < best_val_loss and val_batches_processed > 0:
            best_val_loss = current_val_loss
            best_model_path = os.path.join(stage_output_dir, "best_model.pt")
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved best model (Val Loss: {best_val_loss:.4f})")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= early_stopping_patience:
            print(
                f"\nEarly stopping: validation loss did not improve for "
                f"{early_stopping_patience} epochs, training stops here."
            )
            break

    best_model_path = os.path.join(stage_output_dir, "best_model.pt")
    print(f"Stage '{stage_mode}' finished. Best model: {best_model_path}")
    return best_model_path


def main(args):
    """Run pretraining followed by fine-tuning for every dataset that is present."""
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    datasets_to_train = [
        {"name": "boston", "root": args.boston_data_root},
        {"name": "singapore", "root": args.singapore_data_root},
    ]
    for dataset_info in datasets_to_train:
        dataset_name, data_root = dataset_info["name"], dataset_info["root"]
        if not data_root or not os.path.exists(data_root):
            print(f"Dataset '{dataset_name}' was not found, skipping: {data_root}")
            continue
        print(
            f"\n{'#' * 60}\n# Starting the full training pipeline for dataset: "
            f"{dataset_name.upper()}\n{'#' * 60}"
        )

        print(f"Checking dataset '{dataset_name}' for pretrain samples...")
        pretrain_config = DatasetConfig(load_or_compute_stats(data_root))
        pretrain_dataset = StructuredVideoObjectDataset(
            root_dir=data_root, config=pretrain_config, mode="pretrain"
        )

        if len(pretrain_dataset) == 0:
            print(f"--- Warning: no pretrain samples found for dataset '{dataset_name}'. ---")
            print("--- Skipping pretraining, fine-tuning starts from the initial weights. ---")
            run_training_stage(args, "finetune", dataset_name, data_root, initial_weights_path=None)
        else:
            print(f"--- Found {len(pretrain_dataset)} pretrain samples, starting pretraining. ---")
            pretrain_best_model_path = run_training_stage(args, "pretrain", dataset_name, data_root)
            if pretrain_best_model_path and os.path.exists(pretrain_best_model_path):
                print("\n--- Pretraining finished, starting fine-tuning. ---")
                run_training_stage(
                    args,
                    "finetune",
                    dataset_name,
                    data_root,
                    initial_weights_path=pretrain_best_model_path,
                )
            else:
                print("\n--- Warning: pretraining ran but no valid checkpoint was saved. ---")
                print(f"--- Skipping fine-tuning for '{dataset_name.upper()}'. ---")

    print("\nAll training pipelines finished.")


if __name__ == "__main__":
    config = load_config()
    parser = argparse.ArgumentParser(
        description="Chained pretrain-then-finetune training script for the BEV model"
    )
    parser.add_argument(
        "--boston_data_root",
        default=config.paths.boston_dataset_root,
        type=str,
        help="Root directory of the Boston dataset",
    )
    parser.add_argument(
        "--singapore_data_root",
        default=config.paths.singapore_dataset_root,
        type=str,
        help="Root directory of the Singapore dataset",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=config.paths.runs_root,
        help="Main directory where all results are written",
    )
    parser.add_argument(
        "--validation_split",
        type=float,
        default=0.2,
        help="Fraction of the data used for validation",
    )
    parser.add_argument(
        "--pretrain_epochs", type=int, default=50, help="Number of pretraining epochs"
    )
    parser.add_argument(
        "--finetune_epochs", type=int, default=100, help="Number of fine-tuning epochs"
    )
    parser.add_argument(
        "--pretrain_lr", type=float, default=1e-4, help="Pretraining learning rate"
    )
    parser.add_argument(
        "--finetune_lr", type=float, default=5e-5, help="Fine-tuning learning rate"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size (lower it when memory runs out)",
    )
    parser.add_argument(
        "--num_workers", type=int, default=4, help="Number of data loading workers"
    )
    # Kept for compatibility with earlier runs; the cosine schedule ignores it.
    parser.add_argument(
        "--scheduler_patience", type=int, default=5, help="Learning-rate scheduler patience"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.training.seed,
        help="Random seed for reproducibility",
    )
    args = parser.parse_args()
    main(args)
