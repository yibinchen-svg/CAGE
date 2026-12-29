# Third-party notices

The author's own code is licensed under Apache-2.0 (see `LICENSE`). Everything
listed here keeps its own license and is **not** covered by the root license.
The project as a whole is therefore **non-commercial**: several components below
forbid commercial use.

## Vendored in this repository

| Path | Source | License |
|---|---|---|
| `third_party/stsu/` | `github.com/ybarancan/STSU` (Baran Can et al., *Structured Bird's-Eye-View Traffic Scene Understanding from Onboard Images*, ICCV 2021) | Apache-2.0, (c) the STSU authors |
| `third_party/mmdet/` (configs only) | `github.com/open-mmlab/mmdetection3d`, `configs/nuimages/` and `configs/_base_/datasets/nuim_instance.py` | Apache-2.0, (c) 2018-2019 OpenMMLab |

The STSU repository ships its license at the repository root and names no
copyright holder in it, so the attribution above is to the STSU authors. The
copies here were taken from the research working tree and may contain local
edits made during the research.

## Fetched by `scripts/fetch_third_party.sh`, not redistributed

| Component | Source | License |
|---|---|---|
| ProPainter | `github.com/sczhou/ProPainter` at commit `e870e79` | S-Lab License 1.0, (c) 2023 S-Lab: redistribution and use for **non-commercial** purposes only, commercial use requires permission from the authors. The tree also contains code derived from E2FGVI (CC BY-NC 4.0), STTN (MIT), BasicVSR++ (Apache-2.0) and RAFT (BSD-3-Clause). |
| nuImages Cascade Mask R-CNN checkpoint | `download.openmmlab.com/mmdetection3d/v0.1.0_models/nuimages_semseg/...` | No explicit license is attached to the checkpoint, and it is trained on nuImages, which is non-commercial. |

## Runtime dependencies that are not redistributed

- **Depth Anything V2** — code Apache-2.0; the **Large** weights used here are
  CC BY-NC 4.0 (the Small model is Apache-2.0). Attribution: Yang et al.,
  arXiv:2406.09414.
- **nuScenes / nuImages data** — CC BY-NC-SA 4.0 plus the Motional dataset
  terms. Dataset files are never included in this repository.
- **nuScenes devkit**, mmcv, mmdet, PyTorch and the remaining packages in
  `requirements.txt` keep their own licenses.
