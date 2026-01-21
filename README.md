
|               Meeting Scene               |                RoboArm Scene                |
| :---------------------------------------: | :-----------------------------------------: |
| <img src="gifs/defense.gif" width="400"/> | <img src="gifs/roboarm01.gif" width="400"/> |

|                RoboDog Scene                | Multiple Tracking (with [mvtracker](https://github.com/ethz-vlg/mvtracker)) |
| :-----------------------------------------: | :-------------------------------------------------------------------------: |
| <img src="gifs/robodog01.gif" width="400"/> |             <img src="gifs/multiple_tracking.gif" width="400"/>             |

## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Usage](#usage)
  - [Demo data preparation](#demo-data-preparation)
    - [MultiCamVideo-Dataset](#multicamvideo-dataset)
    - [MultiCamRobolab](#multicamrobolab)
- [Running](#running)
  - [Basic Usage](#basic-usage)

# Overview

# Installation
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