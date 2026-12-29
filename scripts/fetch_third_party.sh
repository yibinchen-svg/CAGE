#!/usr/bin/env bash
# Fetch the third-party components that are not redistributed with this
# repository. See THIRD_PARTY_NOTICES.md for their licenses.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ProPainter (S-Lab License 1.0, non-commercial use only).
PROPAINTER_DIR="$ROOT/third_party/propainter"
if [ -d "$PROPAINTER_DIR" ]; then
    echo "ProPainter already present at $PROPAINTER_DIR"
else
    git clone https://github.com/sczhou/ProPainter.git "$PROPAINTER_DIR"
    git -C "$PROPAINTER_DIR" checkout e870e79
fi

# Cascade Mask R-CNN checkpoint trained on nuImages.
MMDET_DIR="$ROOT/third_party/mmdet"
CHECKPOINT="$MMDET_DIR/cascade_mask_rcnn_r50_fpn_1x_nuim_20201008_195342-1147c036.pth"
if [ -f "$CHECKPOINT" ]; then
    echo "Checkpoint already present at $CHECKPOINT"
else
    mkdir -p "$MMDET_DIR"
    curl -L -o "$CHECKPOINT" \
        "https://download.openmmlab.com/mmdetection3d/v0.1.0_models/nuimages_semseg/cascade_mask_rcnn_r50_fpn_1x_nuim/cascade_mask_rcnn_r50_fpn_1x_nuim_20201008_195342-1147c036.pth"
fi

echo "Done. The Depth Anything V2 weights are downloaded by transformers on first use."
