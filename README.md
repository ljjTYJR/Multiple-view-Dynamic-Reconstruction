## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Usage](#usage)
  - [Demo data preparation](#demo-data-preparation)
    - [MultiCamVideo-Dataset](#multicamvideo-dataset)
- [Running](#running)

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
You can download some demo videos via:


# Running
1. Extract the prior depth:
```bash
python preprocess_depth.py --input $SCENE_DIR
```
2. Run the multiple camera SLAM
```bash
```
3. Run the dense (wide-baseline) optical flow estimation
```bash
python cvd_opt/preprocess_flow_multi.py --model_type ufm --model infinity1096/UFM-Base --scene_name multi_cam \
--datapath /media/shuo/T7/robolab/scripts/processed_clips/11_08/robodog_04/cam01 /media/shuo/T7/robolab/scripts/processed_clips/11_08/robodog_04/cam02
```
4. Run the post-processing optimization based on the coarse poses and optical flow
```bash
python cvd_opt/cvd_opt_multi_cam.py --scene_dir /media/shuo/T7/robolab/scripts/processed_clips/11_08/robodog_04 --flow_dir cache_flow/multi_cam --output_dir outputs_cvd/multi_cam --num_cams 2
```