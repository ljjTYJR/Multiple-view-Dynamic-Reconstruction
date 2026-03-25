# Dense Dynamic Scene Reconstruction and Camera Pose Estimation from Multi-View Videos

<p align="center">
  <a href="https://arxiv.org/abs/2603.12064"><img src="https://img.shields.io/badge/arXiv-2603.12064-b31b1b.svg" alt="arXiv"></a>
</p>

<p align="center">
  <b>Shuo Sun<sup>1</sup>, Unal Artan<sup>1</sup>, Malcolm Mielle<sup>2</sup>, Achim J. Lilienthal<sup>1,3</sup>, Martin Magnusson<sup>1</sup></b>
  <br>
  <sup>1</sup> Örebro University, Sweden &nbsp;|&nbsp;
  <sup>2</sup> Schindler Group &nbsp;|&nbsp;
  <sup>3</sup> Technical University of Munich, Germany
</p>

<p align="center">
  <img src="gifs/teaser-1.png" width="800"/>
</p>

> Given synchronized multi-view videos and camera intrinsics, our pipeline jointly reconstructs dense dynamic 3D scenes
> and estimates per-camera poses — combining multi-camera SLAM, monocular depth estimation, optical flow, and
> scale-consistent video depth optimization.

---

## Reconstruction Examples

|               Meeting Scene               |                RoboArm Scene                |
| :---------------------------------------: | :-----------------------------------------: |
| <img src="gifs/defense.gif" width="400"/> | <img src="gifs/roboarm01.gif" width="400"/> |

|                RoboDog Scene                | Multiple Tracking (with [mvtracker](https://github.com/ethz-vlg/mvtracker)) |
| :-----------------------------------------: | :-------------------------------------------------------------------------: |
| <img src="gifs/robodog01.gif" width="400"/> |             <img src="gifs/multiple_tracking.gif" width="400"/>             |

|             Multi-Camera Scene              |                  Human Scene                  |
| :-----------------------------------------: | :-------------------------------------------: |
| <img src="gifs/multi_cam.gif" width="400"/> | <img src="gifs/human_clean.gif" width="400"/> |

---

## Table of Contents

- [Overview](#overview)
- [TODO](#todo)
- [Installation](#installation)
- [Running](#running)
- [Dataset](#dataset)
- [Visualization](#visualization)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

---

## Overview

<p align="center">
  <img src="gifs/overview_v2-1.png" width="800"/>
</p>

This repository implements a multi-stage pipeline for **dense dynamic scene reconstruction** and **camera pose estimation**
from synchronized multi-view videos:

---

## TODO

- [ ] Dataset processing and uploading

---

## Installation

```bash
# 1. Clone with submodules
git clone --recursive git@github.com:ljjTYJR/multiple-view-dynamic-reconstruction.git
cd multiple-view-dynamic-reconstruction

# 2. Create environment (uses uv — install via: pip install uv)
uv venv .venv --python=3.10
source .venv/bin/activate

# 3. Install PyTorch (CUDA 11.8)
uv pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu118

# 4. Install dependencies
uv pip install -r requirements.txt

# 5. Install local packages
uv pip install --no-build-isolation thirdparty/lietorch
uv pip install --no-build-isolation thirdparty/pytorch_scatter
uv pip install --no-build-isolation .
uv pip install --no-build-isolation -e submodules/ufm/UniCeption/
uv pip install --no-build-isolation -e submodules/ufm/
```

---

## Running

### Full Pipeline

```bash
python demo_all.py \
  --scene_dir /path/to/scene \
  --calib calib/kinect_crop.txt \
  --stride 1 \
  --model_type megasam \
  --prior_depth \
  --depth_model_size l \
  --flow_model_type ufm \
  --flow_model infinity1096/UFM-Base
```

### Key Arguments

| Argument             | Default   | Description                                                 |
| -------------------- | --------- | ----------------------------------------------------------- |
| `--scene_dir`        | required  | Scene directory with `cam01/`, `cam02/`, ... subdirectories |
| `--calib`            | required  | Camera calibration file (`fx fy cx cy`)                     |
| `--stride`           | `1`       | Frame stride for SLAM                                       |
| `--model_type`       | `megasam` | SLAM backend: `megasam` or `droid`                          |
| `--prior_depth`      | off       | Use monocular depth as SLAM prior                           |
| `--depth_model_size` | `l`       | UniDepth model size: `s` (faster) or `l` (better)           |
| `--flow_model_type`  | `ufm`     | Optical flow model: `ufm` or `raft`                         |
| `--filter_thresh`    | `2.4`     | SLAM filter threshold                                       |
| `--keyframe_thresh`  | `4.0`     | SLAM keyframe selection threshold                           |

### Optimization Weights

| Argument     | Default | Description                       |
| ------------ | ------- | --------------------------------- |
| `--w_ratio`  | `1.0`   | Scale ratio consistency weight    |
| `--w_flow`   | `0.2`   | Optical flow consistency weight   |
| `--w_si`     | `0.1`   | Scale-invariant depth weight      |
| `--w_grad`   | `0.2`   | Depth gradient smoothness weight  |
| `--w_normal` | `1.0`   | Surface normal consistency weight |

### Skip Stages

Use `--skip_slam`, `--skip_depth`, `--skip_flow`, or `--skip_optimization` to skip individual pipeline stages
when rerunning with cached intermediate results.

---

## Dataset

We provide demo datasets on HuggingFace:

| Dataset                                                                                | Description                                        | Size   |
| -------------------------------------------------------------------------------------- | -------------------------------------------------- | ------ |
| [MultiCamRobolab](https://huggingface.co/datasets/shuooru/MultiCamRobolab)             | Multi-camera robotic lab scenes (RoboDog, RoboArm) | ~68 MB |
| [MultiCamVideo-Dataset](https://huggingface.co/datasets/shuooru/MultiCamVideo-Dataset) | Multi-camera video sequences                       | —      |

### Download

```bash
# Install huggingface_hub if needed
pip install huggingface_hub

# Download MultiCamRobolab
huggingface-cli download shuooru/MultiCamRobolab --repo-type dataset --local-dir ./data/MultiCamRobolab
```

### Usage

Each scene directory should follow this structure:

```
scene/
├── cam01/          # images for camera 1 (e.g., 000000.jpg, 000001.jpg, ...)
├── cam02/          # images for camera 2
└── ...
```

Then run the pipeline with the provided calibration file:

```bash
python demo_all.py \
  --scene_dir ./data/MultiCamRobolab/robotdog_01 \
  --calib calib/kinect_crop.txt \
  --model_type megasam \
  --prior_depth
```

---

## Visualization

### Viser (interactive 3D viewer)

```bash
python viser_est.py \
  --traj-ids 1 2 \
  --max_frames 200 \
  --data_path /path/to/scene \
  --pose_dir /path/to/result
```

### Rerun

```bash
python rerun_est.py \
  --traj-ids 1 2 \
  --max_frames 200 \
  --data_path /path/to/scene \
  --pose_dir /path/to/result
```

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{sun2026dense,
  title   = {Dense Dynamic Scene Reconstruction and Camera Pose Estimation from Multi-View Videos},
  author  = {Sun, Shuo and Artan, Unal and Mielle, Malcolm and Lilienthal, Achim J. and Magnusson, Martin},
  journal = {arXiv preprint arXiv:2603.12064},
  year    = {2026}
}
```

---

## Acknowledgements

Our work builds on the following open-source projects:

- [MegaSAM](https://github.com/mega-sam/mega-sam) — SLAM backend
- [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM) — SLAM backbone
- [UniDepth](https://github.com/lpiccinelli-eth/UniDepth) — Monocular depth estimation
- [UFM](https://github.com/UniFlowMatch/UFM) — UFM: A Unified Dense Image Correspondence Estimator for both Optical Flow & Wide Baseline Matching Tasks.
- [VGGT](https://github.com/facebookresearch/vggt) — Visual geometry grounded transformer
- [mvtracker](https://github.com/ethz-vlg/mvtracker) — Multi-view tracking
