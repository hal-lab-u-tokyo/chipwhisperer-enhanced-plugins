# Chipwhisperer-Enhanced-Plugins
![latest release](https://img.shields.io/github/v/release/hal-lab-u-tokyo/chipwhisperer-enhanced-plugins?include_prereleases)
[![Build & Test for Linux](https://github.com/hal-lab-u-tokyo/chipwhisperer-enhanced-plugins/actions/workflows/buildTestOnLinux.yml/badge.svg?branch=master)](https://github.com/hal-lab-u-tokyo/chipwhisperer-enhanced-plugins/actions/workflows/buildTestOnLinux.yml)
[![Build & Test for macOS](https://github.com/hal-lab-u-tokyo/chipwhisperer-enhanced-plugins/actions/workflows/buildTestOnMacOS.yml/badge.svg?branch=master)](https://github.com/hal-lab-u-tokyo/chipwhisperer-enhanced-plugins/actions/workflows/buildTestOnMacOS.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
![Docker Pulls](https://img.shields.io/docker/pulls/tkojima0107/cw-ext-notebooks)


This repository provides enhanced plugins for the [Chipwhisperer](https://github.com/newaetech/chipwhisperer) framework, which is a popular platform for hardware security research. The plugins extend the capabilities of Chipwhisperer by providing support for various hardware platforms, capture devices, and analysis algorithms, as shown in the figure below.

<img src="./docs/assets/images/overview.png" alt="Chipwhisperer Enhanced Plugins Overview" width="300">

[Detailed documentation](./docs/README.md) is available in the `docs` directory.

Technical details of the plugins are also described in the following paper:

```
Takuya Kojima, Masaki Morita, Hideki Takase, and Hiroshi Nakamura, "An Open-Source Framework for Efficient Side-Channel Analysis on Cryptographic Implementations", IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems (TCAD). DOI: 10.1109/TCAD.2026.3654878. 
```

We hope that those who use this repository for their research will cite this paper in their publications.


## Extended features
### Supported hardware platforms
* SAKURA-X board configured with SASEBO-GIII sample design
* ESP32
* [SAKURA-X shell](https://github.com/hal-lab-u-tokyo/sakura-x-shell)
* [CW305-shell](https://github.com/hal-lab-u-tokyo/cw305-shell)
* [CW310-shell](https://github.com/lila-tsukuba/cw310-shell)
* [VexRiscv_SCA](https://github.com/hal-lab-u-tokyo/VexRiscv_SCA)
* AES Examples in [sca_design_repo](https://github.com/hal-lab-u-tokyo/sca_design_repo) based on the both shells
  * RTL implementations and HLS implementations


### Capture devices
* VISA compatible oscilloscopes
  * Keysight Infiniviion 40000 (MSO-X 4101A tested)
  * Rigol MSO8000 (MSO8104 tested)
* PicoScope via `pypicosdk` (see the [usage guide](./docs/picoscope.md) for details)
  * 3000E series (3418E tested)
  * 6000E series (6426E tested)

  
You can integrate your own VISA-compatible oscilloscopes by creating a custom class that inherits from the provided base class.

### Analysis algorithms
* Many-core/GPU-accelerated Correlation Power Analysis
  * OpenMP parallelization for multi-core CPUs
  * CUDA for NVIDIA GPUs
  * OpenCL for NVIDIA, AMD, Intel and Apple GPUs
  * Quad-precision floating-point emulation for double-precision-only CPU (e.g, Apple Silicon CPUs)
  * Double-precision floating-point emulation in OpenCL for single-precision-only GPUs (e.g., Apple Silicon GPUs, Intel Arc GPUs)


## Note for Cloning

This repository uses submodules to manage dependencies and related projects. To ensure all submodules are properly initialized and updated, use the following command when cloning:

```
git clone --recursive https://github.com/hal-lab-u-tokyo/chipwhisperer-enhanced-plugins
```

If you have already cloned the repository without the `--recursive` flag, you can initialize and update the submodules manually by running:

```bash
git submodule update --init --recursive
```

## Versioning

This project follows the version of ChipWhisperer for which compatibility has been verified.


## Directory structure
* lib: python library source
* hardware: target hardware related files and submodules
* notebooks: Sample Jupyter Notebooks
* udev-rules: udev rule file for devices related to side-channel attack evaluation
* docs: documentation files
* cpp_libs: C++ library source
* docker: Dockerfile for building docker images and docker-compose files for running the analysis environment

## Getting Started
See the Setup Guide of [documentation](./docs/README.md) for instructions on how to set up the environment and run the analysis.

## Code Samples
* [Trace acquisition](./notebooks/acquire_traces_code.ipynb)
* [GUI-based acquisition of traces with a ChipWhisperer scope](./notebooks/acquire_traces_cw_scope.ipynb)
* [GUI-based acquisition of traces with a VISA oscilloscope](./notebooks/acquire_traces_with_visa_scope.ipynb)

## Tutorials
* [Tutorial 1: 1st-order CPA on DPA Contest V2 dataset](./notebooks/tutorial_cpa.ipynb)
* [Tutorial 2: 2nd-order CPA on ASCAD dataset](./notebooks/tutorial_socpa.ipynb)

## Open Datasets
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15707560.svg)](https://doi.org/10.5281/zenodo.15707560)

We provide several open datasets for benchmarking side-channel attacks.
The datasets provided here were generated and evaluated as part of the research presented in our aforementioned paper.
These datasets are specifically organized for research on non-profiling side-channel attacks. They feature traces corresponding to a fixed single key and exclude any masking values.

See the [datasets directory](./datasets/README.md) for more details.

## Our Related Projects
* [cw_ml_plugins](https://github.com/hal-lab-u-tokyo/cw_ml_plugin): A collection of machine learning based attack plugins for ChipWhisperer.


## Special Thanks to Those Who Assisted in this development
* Masaki Morita
* Youhyun Kim
