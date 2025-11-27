## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Usage](#usage)

# Overview

# Installation
We use `uv` to manage our Python environments.
To create the environment for this project, run the following command:

```bash
uv venv .venv --python=3.10
git submodule update --init --recursive # install third-parties and submodules
uv pip install --no-build-isolation thirdparty/lietorch
uv pip install --no-build-isolation thirdparty/pytorch_scatter
uv pip install --no-build-isolation .
uv pip install --no-build-isolation -e submodules/ufm/UniCeption/
uv pip install --no-build-isolation -e submodules/ufm/
```


# Usage