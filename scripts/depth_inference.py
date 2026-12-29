"""Depth alignment: map relative depth maps to metric depth with a small U-Net."""

import argparse
import glob
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from src.common.config import load_config

# import torch.optim as optim  # the optimizer is only needed for training
# from torch.utils.data import Dataset, DataLoader, random_split  # training only


class DoubleConv(nn.Module):
    """(Convolution => BatchNorm => ReLU) * 2"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        # The upsampled tensor can be one pixel smaller than the skip connection,
        # so pad it to the size of x2 before concatenating.
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class DepthMappingNet(nn.Module):
    """Lightweight U-Net that turns one relative depth map into metric depth."""

    def __init__(self):
        super(DepthMappingNet, self).__init__()
        self.inc = DoubleConv(1, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.up1 = Up(256, 128)
        self.up2 = Up(128, 64)
        self.outc = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x = self.up1(x3, x2)
        x = self.up2(x, x1)
        logits = self.outc(x)
        return logits


# The dataset is only needed for training and stays commented out for inference.
# class DepthDataset(Dataset):
#     def __init__(self, relative_depth_dir, lidar_depth_dir, resize_shape=None):
#         self.relative_paths = sorted(glob.glob(os.path.join(relative_depth_dir, '*.npy')))
#         self.lidar_paths = sorted(glob.glob(os.path.join(lidar_depth_dir, '*.npy')))
#         self.resize_shape = resize_shape  # (width, height)
#
#         assert len(self.relative_paths) == len(self.lidar_paths), "Depth map counts differ"
#         assert len(self.relative_paths) > 0, "Depth directories are empty"
#
#     def __len__(self):
#         return len(self.relative_paths)
#
#     def __getitem__(self, idx):
#         relative_depth = np.load(self.relative_paths[idx]).astype(np.float32)
#         lidar_depth = np.load(self.lidar_paths[idx]).astype(np.float32)
#
#         # Image resizing
#         if self.resize_shape:
#             rel_img = Image.fromarray(relative_depth)
#             lidar_img = Image.fromarray(lidar_depth)
#
#             relative_depth = np.array(
#                 rel_img.resize(self.resize_shape, Image.Resampling.BILINEAR)
#             )
#             lidar_depth = np.array(lidar_img.resize(self.resize_shape, Image.Resampling.NEAREST))
#
#         # Normalise the input
#         min_val, max_val = relative_depth.min(), relative_depth.max()
#         if max_val > min_val:
#             relative_depth = (relative_depth - min_val) / (max_val - min_val)
#
#         relative_depth_tensor = torch.from_numpy(relative_depth).unsqueeze(0)
#         lidar_depth_tensor = torch.from_numpy(lidar_depth).unsqueeze(0)
#
#         return relative_depth_tensor, lidar_depth_tensor


# The training routine is only needed to fit the mapping network and stays
# commented out, inference loads the stored weights instead.
# def train_mapping_network(relative_depth_dir, lidar_depth_dir,
#                           model_save_path='best_mapping_model.pth', epochs=50,
#                           batch_size=4, lr=1e-4, patience=5, resize_shape=(800, 450)):
#     print("--- Start training the depth mapping network ---")
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     print(f"Device: {device}")
#
#     # Prepare the data
#     dataset = DepthDataset(relative_depth_dir, lidar_depth_dir, resize_shape=resize_shape)
#     val_percent = 0.15
#     n_val = int(len(dataset) * val_percent)
#     n_train = len(dataset) - n_val
#     train_dataset, val_dataset = random_split(dataset, [n_train, n_val])
#     train_loader = DataLoader(
#         train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True
#     )
#     val_loader = DataLoader(
#         val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
#     )
#
#     model = DepthMappingNet().to(device)
#     optimizer = optim.Adam(model.parameters(), lr=lr)
#     def masked_l1_loss(pred, target):
#         mask = target > 0
#         if mask.sum() == 0: return torch.tensor(0.0, device=pred.device, requires_grad=True)
#         return nn.functional.l1_loss(pred[mask], target[mask])
#
#     best_val_loss = float('inf')
#     patience_counter = 0
#     for epoch in range(epochs):
#         model.train()
#         epoch_loss = 0
#         pbar_train = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [train]")
#         for rel_depth, lidar_depth in pbar_train:
#             rel_depth, lidar_depth = rel_depth.to(device), lidar_depth.to(device)
#             optimizer.zero_grad()
#             pred_abs_depth = model(rel_depth)
#             loss = masked_l1_loss(pred_abs_depth, lidar_depth)
#             if loss.requires_grad:
#                 loss.backward()
#                 optimizer.step()
#                 epoch_loss += loss.item()
#                 pbar_train.set_postfix(loss=loss.item())
#
#         model.eval()
#         val_loss = 0
#         pbar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [val]")
#         with torch.no_grad():
#             for rel_depth, lidar_depth in pbar_val:
#                 rel_depth, lidar_depth = rel_depth.to(device), lidar_depth.to(device)
#                 pred_abs_depth = model(rel_depth)
#                 loss = masked_l1_loss(pred_abs_depth, lidar_depth)
#                 val_loss += loss.item()
#                 pbar_val.set_postfix(loss=loss.item())
#
#         avg_train_loss = epoch_loss / len(train_loader) if len(train_loader) > 0 else 0
#         avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else 0
#         print(f'Epoch {epoch+1}/{epochs} - train loss: {avg_train_loss:.4f}, '
#               f'val loss: {avg_val_loss:.4f}')
#
#         if avg_val_loss < best_val_loss:
#             best_val_loss = avg_val_loss
#             torch.save(model.state_dict(), model_save_path)
#             patience_counter = 0
#             print(f"  -> val loss improved, best model saved to {model_save_path}")
#         else:
#             patience_counter += 1
#             if patience_counter >= patience:
#                 print(f"  -> val loss did not improve for {patience} epochs, stopping early.")
#                 break
#
#     print("--- Training finished ---")


def run_inference(relative_depth_dir, output_dir, model_path='best_mapping_model.pth',
                  train_shape=(800, 450), original_shape=(1600, 900)):
    """Predict metric depth for every relative depth map of a directory."""
    print(f"\n--- Start inference, saving {relative_depth_dir} to {output_dir} ---")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model = DepthMappingNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    os.makedirs(output_dir, exist_ok=True)

    relative_paths = sorted(glob.glob(os.path.join(relative_depth_dir, '*.npy')))
    for path in tqdm(relative_paths, desc="Inference"):
        relative_depth = np.load(path).astype(np.float32)

        # Resize the input at inference too, so it matches the training resolution.
        rel_img = Image.fromarray(relative_depth)
        resized_rel_depth = np.array(rel_img.resize(train_shape, Image.Resampling.BILINEAR))

        # Normalise the input the same way as during training.
        min_val, max_val = resized_rel_depth.min(), resized_rel_depth.max()
        if max_val > min_val:
            normalized_depth = (resized_rel_depth - min_val) / (max_val - min_val)
        else:
            normalized_depth = np.zeros_like(resized_rel_depth)

        input_tensor = torch.from_numpy(normalized_depth).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            pred_abs_depth_tensor = model(input_tensor)

        pred_abs_depth_np = pred_abs_depth_tensor.squeeze().cpu().numpy()

        # Restore the prediction to the original image size.
        pred_img = Image.fromarray(pred_abs_depth_np)
        final_depth = np.array(pred_img.resize(original_shape, Image.Resampling.BILINEAR))

        filename = os.path.basename(path)
        output_path = os.path.join(output_dir, filename)
        np.save(output_path, final_depth)

    print(f"--- Inference finished, results saved to {output_dir} ---")


if __name__ == '__main__':
    config = load_config()

    parser = argparse.ArgumentParser()
    parser.add_argument('--relative-depth-dir', default=config.paths.depth_root)
    parser.add_argument('--output-dir', default=config.paths.real_depth_root)
    parser.add_argument('--model-path', default='best_mapping_model.pth')
    args = parser.parse_args()

    ORIGINAL_SHAPE = (1600, 900)
    # The size the model was trained at; inputs are resized to it before inference.
    TRAIN_SHAPE = (800, 450)

    # Training is skipped, inference runs on the stored weights.
    # print("Training stage skipped, running inference directly...")
    # train_mapping_network(
    #     relative_depth_dir=args.relative_depth_dir,
    #     lidar_depth_dir=config.paths.cam_points_root,
    #     model_save_path=args.model_path,
    #     epochs=50,
    #     batch_size=2,  # start from a small value such as 2 or 4
    #     lr=1e-4,
    #     patience=5,
    #     resize_shape=TRAIN_SHAPE
    # )

    # relative_depth_dir holds the relative depth maps, output_dir receives the predictions.
    run_inference(
        relative_depth_dir=args.relative_depth_dir,
        output_dir=args.output_dir,
        model_path=args.model_path,
        train_shape=TRAIN_SHAPE,
        original_shape=ORIGINAL_SHAPE
    )
