# Dense Dynamic Scene Reconstruction and Camera Pose Estimation from Multi-View Videos

> Reconstruct the dynamic scenes and estimate camera poses from multi-view videos.

**Some reconstruction examples:**
|               Meeting Scene               |                RoboArm Scene                |
| :---------------------------------------: | :-----------------------------------------: |
| <img src="gifs/defense.gif" width="400"/> | <img src="gifs/roboarm01.gif" width="400"/> |

|                RoboDog Scene                | Multiple Tracking (with [mvtracker](https://github.com/ethz-vlg/mvtracker)) |
| :-----------------------------------------: | :-------------------------------------------------------------------------: |
| <img src="gifs/robodog01.gif" width="400"/> |             <img src="gifs/multiple_tracking.gif" width="400"/>             |

|             Multi-Camera Scene              |                  Human Scene                  |
| :-----------------------------------------: | :-------------------------------------------: |
| <img src="gifs/multi_cam.gif" width="400"/> | <img src="gifs/human_clean.gif" width="400"/> |

## Table of Contents

- [Dense Dynamic Scene Reconstruction and Camera Pose Estimation from Multi-View Videos](#dense-dynamic-scene-reconstruction-and-camera-pose-estimation-from-multi-view-videos)
  - [Table of Contents](#table-of-contents)
- [Overview](#overview)
- [Installation](#installation)
  - [Prerequisites](#prerequisites)
- [Usage](#usage)
  - [Demo data preparation](#demo-data-preparation)
    - [MultiCamVideo-Dataset](#multicamvideo-dataset)
    - [MultiCamRobolab](#multicamrobolab)
- [Running](#running)
  - [Basic Usage](#basic-usage)
  - [Visualization](#visualization)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

# Overview

[![arXiv](https://img.shields.io/badge/arXiv-2603.12064-b31b1b.svg)](https://arxiv.org/abs/2603.12064)

<!-- TODO: Add project description here -->

# Installation

## Prerequisites

<!-- TODO: Add system requirements (CUDA version, GPU memory, OS, etc.) -->

We use `uv` to manage our Python environments.
To create the environment for this project, run the following command:

```bash
uv venv .venv --python=3.10
uv pip install -r requirements.txt
git submodule update --init --recursive # install third-parties and submodules
uv pip install --no-build-isolation thirdparty/lietorch
uv pip install --no-build-isolation thirdparty/pytorch_scatter
uv pip install --no-build-isolation .
uv pip install --no-build-isolation -e submodules/ufm/UniCeption/
uv pip install --no-build-isolation -e submodules/ufm/
```

# Usage

## Demo data preparation
### MultiCamVideo-Dataset
We extract some demo videos from the dataset [MultiCamVideo-Dataset](https://huggingface.co/datasets/KlingTeam/MultiCamVideo-Dataset)

### MultiCamRobolab
You can get a demo camera image directory via: https://huggingface.co/datasets/shuooru/MultiCamRobolab

# Running

## Basic Usage
```bash
python demo_all.py \
  --scene_dir /path/to/your/scene \
  --calib calib/kinect_crop.txt \
  --stride 1 \
  --model_type megasam \
  --filter_thresh 0.0 \
  --keyframe_thresh 0.0 \
  --prior_depth \
  --depth_model_size l \
  --flow_model_type ufm \
  --flow_model infinity1096/UFM-Base
```

## Visualization

**viser**
```python
python viser_est.py \
  --traj-ids 1 2 \
  --max_frames 200 \
  --data_path /path/to/your/scene \
  --pose_dir /path/to/result \
```

**rerun**
```python
python rerun_est.py \
  --traj-ids 1 2 \
  --max_frames 200 \
  --data_path /path/to/your/scene \
  --pose_dir /path/to/result
```

# Citation

If you find this work useful, please cite:

```bibtex
@article{sun2026dense,
  title   = {Dense Dynamic Scene Reconstruction and Camera Pose Estimation from Multi-View Videos},
  author  = {Sun, Shuo and Artan, Unal and Mielle, Malcolm and Lilienthal, Achim J. and Magnusson, Martin},
  journal = {arXiv preprint arXiv:2603.12064},
  year    = {2026}
}
```


# Acknowledgements

Our work is built upon the following open-source projects:
- [megasam](https://github.com/mega-sam/mega-sam)
- [VGGT](https://github.com/facebookresearch/vggt)
- [UFM](https://github.com/UniFlowMatch/UFM)
