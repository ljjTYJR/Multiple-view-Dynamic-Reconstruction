## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Usage](#usage)
  - [Demo data preparation](#demo-data-preparation)
    - [MultiCamVideo-Dataset](#multicamvideo-dataset)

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