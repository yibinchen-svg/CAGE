# CAGE — Controllable Agent Generation

Implementation of the master's thesis *VLM-Powered Controllable Agent Generation
in Driving Environments* (The University of Tokyo, 2026).

CAGE restores an erased traffic agent in a real driving scene. A vision-language
model reads the camera views together with a natural-language instruction and
proposes coarse image-space anchors; a back-projection step maps those anchors
into BEV using the estimated depth and the camera calibration; a spatiotemporal
Transformer then refines them into the agent's trajectory, size and heading,
conditioned on the BEV context.

## Thesis

*VLM-Powered Controllable Agent Generation in Driving Environments*, master's
thesis, The University of Tokyo, 2026.

The thesis proposes CAGE, a two-stage framework for controllable traffic-agent
generation: a vision-language model reads camera views and a natural-language
instruction to produce coarse semantic proposals, and a spatiotemporal
Transformer refines them against BEV features so that the restored agent is
metrically consistent with the scene. It is evaluated on nuScenes under an
agent-restoration setting, where an erased vehicle has to be reconstructed.
The author's name and the identifiers that are not needed for citation (student
number, supervisor, laboratory members, acknowledgements) are deliberately left
out.

```bibtex
@mastersthesis{cage2026,
  title  = {VLM-Powered Controllable Agent Generation in Driving Environments},
  year   = {2026},
  school = {The University of Tokyo}
}
```

## Pipeline

Stages are run from the project root, in this order:

1. `scripts/generate_annotations.py` — BEV rasters (10 foreground categories
   plus four semantic area types), centerlines, depth maps and the per-log
   target dictionaries. BEV covers x 1–50 m, y −25–25 m at 0.25 m per pixel;
   scenes are sliced into 9-frame segments with a 4-frame overlap.
2. `scripts/build_patched_dataset.py` — agent erasing: the target vehicle is
   masked out of the BEV layers and removed from the camera frames (Cascade
   R-CNN instance masks, ProPainter inpainting), with the depth maps repaired
   to stay consistent. One `.npz` per sample group.
3. `scripts/query_vlm_for_bev.py` — semantic interpretation: the instruction
   and the erased video go to Gemini, which returns the reference trajectory
   and size stored as `ref_loc` / `ref_size`.
4. `scripts/train_vlm_deviation_model.py` — learns the systematic offset of
   the VLM anchors and writes the corrected prompts (`fake_loc`).
5. `scripts/train.py` — refinement training: pretrain on the corrected prompt,
   then finetune on the VLM prompt, per city, writing to
   `runs/<city>/<stage>/`.
6. `scripts/evaluate.py`, `scripts/visualize_predictions.py` — comparison
   against a baseline checkpoint, with ADE/FDE figures.

`scripts/depth_inference.py` runs the U-Net that maps relative depth to metric
depth; the `tools/` scripts are small inspection utilities.

## Layout

```
configs/defaults.yml     data roots, BEV geometry, annotation grouping
src/common/              config loading, BEV geometry, collation, statistics
src/annotation/          stage 1
src/data_patching/       stage 2
src/models/              refinement network, GMM loss, dataset
src/vlm/                 Gemini client, back-projection error, error analysis
scripts/                 entry points
tools/                   inspection utilities
third_party/             vendored code, unmodified
runs/                    training artifacts (checkpoints, logs, loss plots)
outputs/                 evaluation figures
```

`configs/defaults.yml` carries placeholder data roots; point them at your own
nuScenes dump and preprocessed trees before running anything.
Paths that live inside the repository (`runs`, `outputs`) are relative to the
project root, and every directory the pipeline writes is created by the stage
that writes it.

## Third-party code

The author's own code is Apache-2.0 (`LICENSE`); the components below keep
their own licenses, listed with their sources in `THIRD_PARTY_NOTICES.md`.
Because of them the project as a whole is non-commercial.

- `stsu/` — nuScenes map dataset helpers from STSU (Baran Can et al., ICCV
  2021), Apache-2.0. `stsu/nuscenes/utils.py` and `stsu/utils.py` are used by
  the annotation stage; the rest of that package is unused and still imports
  the original `src.data` paths.
- `mmdet/` — the nuImages Cascade Mask R-CNN config and its `_base_` tree from
  mmdetection3d, Apache-2.0.
- `propainter/` — ProPainter, cloned from `github.com/sczhou/ProPainter` at
  commit `e870e79`. Its license permits non-commercial redistribution only and
  the tree contains code derived from E2FGVI (CC BY-NC 4.0), so it is not
  committed here: `scripts/fetch_third_party.sh` clones it.

## Model weights

Weights and checkpoints are not committed (see `.gitignore`):

- `third_party/propainter/weights/` — ProPainter, recurrent flow completion,
  RAFT and the I3D model used for VFID. Follow the download links in the
  ProPainter README after running the fetch script.
- `third_party/mmdet/cascade_mask_rcnn_r50_fpn_1x_nuim_*.pth` — Cascade Mask
  R-CNN R-50 FPN trained on nuImages; the fetch script downloads it.
- The refinement checkpoints of the thesis runs are not included. `runs/` keeps
  their loss curves and epoch logs; train with `scripts/train.py` to obtain a
  checkpoint.

## Requirements

`requirements.txt` lists the Python packages. The thesis experiments used two
environments: Python 3.8.4 with PyTorch 1.13.1 (CUDA 11.7 wheels) for training
and evaluation, and Python 3.10 for the VLM stage. The agent-erasing stage
additionally needs `mmcv` / `mmdet` matching that torch build, plus the
dependencies in `third_party/propainter/requirements.txt`.

## Notes on this release

**BEV box rasterisation.** Rotated boxes used to be rotated in raster space,
which turns every box by 90 degrees, and each script patched that with its own
angle correction (`yaw_img`, `yaw_correction`). Boxes are now built in the ego
frame and mapped corner by corner in `src/common/bev_geometry.py`, and those
corrections are gone. The affected places are the annotation visibility test,
the erase masks and the comparison figures. The vehicle-erasing raster that
builds the training samples was already correct, and the yaw metric has always
been computed on the wrapped angle, so neither the logged `val_yaw_deg` nor the
trained weights change because of this fix. What does change is which agents
pass the visibility test and are selected as restoration targets, and every
figure that draws a box.

**Alignment with the thesis.** The refinement network follows the thesis:
N parallel location heads, a mode-aligned heading head that predicts sine and
cosine, and a heading loss on the wrapped angle difference with unit weights.
The checkpoints under `runs/` predate this alignment and do not load with the
current model definition; retrain with `scripts/train.py` to reproduce the
numbers reported in the thesis.

**AI assistance.** The research design, experiments and results are the
author's. The code was reorganised and cleaned up with the help of an AI coding
assistant: files and modules were renamed, comments were translated to English,
duplicated helpers were merged, and two scripts that did not parse were
repaired.

**Camera-view erasing is not wired in.** The module that produced the instance
masks and the ProPainter-inpainted frames was lost, so
`scripts/build_patched_dataset.py` no longer writes `masks`, `frames`,
`modified_frames` or `depth_maps`; it still writes everything the training and
evaluation stages read. `src/data_patching/object_masking.py`,
`depth_inpainting.py`, `pv_overlay.py` and `pv_depth_comparison.py` are kept as
the standalone helpers of that stage. The comparison module that used to sit in
`src/data_patching/prediction_comparison.py` was dropped: it read keys the
samples do not have, and `scripts/evaluate.py` and
`scripts/visualize_predictions.py` cover the same ground.

**Camera-frame rasters.** The BEV rasters are rendered by STSU in the camera
frame, while the box helpers in `src/common/bev_geometry.py` map ego-frame
coordinates, so drawn boxes sit a constant camera-mount offset (about 1.7 m for
CAM_FRONT) away from the rendered masks. This is left uncorrected on purpose:
the offset is constant, the erasing step matches whole blobs by IoU, and the
VLM anchor back-projection already uses the full camera-to-vehicle matrix.

**Reconstructed code.** `tools/check_projection_consistency.py` was rewritten
because the surviving arithmetic did not match the stored matrices; the file
says so in its header.

**Checkpoints are not included.** The refinement checkpoints of the thesis runs
were not kept, so `runs/` holds the loss curves and epoch logs only.
`scripts/evaluate.py` and `scripts/visualize_predictions.py` need a checkpoint
you train yourself, or one passed with their flags.

**Verification.** The tree was checked statically only: every first-party
module parses, imports resolve, no non-ASCII characters remain, and the
vendored code, prompts and figures hash-match the original working tree. The
pipeline has not been run end to end.

---

## A personal note

*This was my master's research. I didn't go into the automotive industry, and
AI has drifted out of my work—I just don't do research anymore. I was a beginner
when I wrote this, with no systematic training in computer science and no idea
how to look after my code, so what remains here is only part of what there once
was. That I could lean on AI to mend it is the only reason this repository is
fit to be shown on GitHub at all: a small thing kept for memory.*

*I still remember the rhythm of those weeks: asleep at three, up at half past
six. I remember the night before the deadline, when the result finally came back
passable. It was hard but full, and I find that I miss it.*

*I miss the life I had in Japan, and the years at UTokyo when I understood so
little. I miss that hard time that still ended well. And I am moved, still, by
the person who kept me company through the worst of it and is still here: my
girlfriend.*

*Whether any of this is still worth anything as research, I can't tell. But
putting it in order, as a silhouette of one stretch of my life, feels right.
Perhaps it is less a full stop than a comma—like the night I got my zairyu card,
or the morning I finally registered as a student at UTokyo.*
