# Sensor Placement with NPs by Mixture Component Disagreement

Official implementation of the ECML PKDD 2026 paper:

**Sensor Placement with Neural Processes by Mixture Component Disagreement**

## Overview

Selecting informative measurement locations is a fundamental problem in spatial and spatio-temporal modeling. This repository implements a sensor placement framework based on Convolutional Conditional Neural Processes (ConvCNPs) extended with Mixture Density Networks (MDNs).

Unlike standard variance-based acquisition methods, our approach decomposes predictive uncertainty into:

* uncertainty about the latent function, and
* observation noise.

This decomposition enables sensor placement strategies that prioritize locations expected to reduce uncertainty among plausible latent functions rather than regions dominated by noise.

The repository contains code for:

* Training ConvCNP and Mixture Density ConvCNP models.
* Evaluating reconstruction performance.
* Sequential sensor placement using multiple acquisition functions.
* Experiments on MNIST and SST datasets.

## Installation

Create the conda environment:

```bash
conda env create -f environment.yml
conda activate <environment_name>
```

## Datasets

The experiments use:

* MNIST
* SST (Sea Surface Temperature)

Dataset preparation and download procedures are implemented in the codebase. Refer to the dataset-specific configuration files if manual setup is required.

### Data Preparation

Place datasets under `datasets/mnist/` and `datasets/sst/` before running experiments.

```
datasets/mnist/
├── mnist_samples.png
└── raw/
├── train-images-idx3-ubyte
├── train-labels-idx1-ubyte
├── t10k-images-idx3-ubyte
├── t10k-labels-idx1-ubyte
├── train-images-idx3-ubyte.gz
├── train-labels-idx1-ubyte.gz
├── t10k-images-idx3-ubyte.gz
└── t10k-labels-idx1-ubyte.gz

datasets/sst/
├── cmems_mod_bal_phy_my_P1D-m_thetao_9.04E-30.21E_53.01N-65.89N_0.50m_1993-01-01-2023-12-31.nc
├── cmems_mod_bal_phy_my_static_deptho_9.04E-30.21E_53.01N-65.89N.nc
└── cmems_mod_bal_phy_my_static_deptho_lev_9.04E-30.21E_53.01N-65.89N.nc
```

## Training

Training uses predefined hyperparameter configurations.

### Arguments

| Argument    | Description                                       |
| ----------- | ------------------------------------------------- |
| `--train`   | Enable training mode                              |
| `--dataset` | Dataset (`mnist`, `sst`)                          |
| `--K`       | Number of mixture components                      |
| `--device`  | `cuda` or `cpu` (default: None, automatically selected) |

### Example

```bash
python main.py --train --dataset mnist --K 1
```

Training outputs are stored in an experiment directory whose name should be used for evaluation and sensor placement experiments.

## Evaluation

Evaluation uses random sensor placement.

### Arguments

| Argument              | Description                                       |
| --------------------- | ------------------------------------------------- |
| `--dataset`           | Dataset (`mnist`, `sst`)                          |
| `--experiment_folder` | Trained experiment directory                      |
| `--device`            | `cuda` or `cpu` (default: None, automatically selected) |

### Example

```bash
python main.py \
    --dataset mnist \
    --experiment_folder 2026-06-03_17-35-17_417f3547
```

## Sensor Placement

Run sequential sensor placement experiments using one of the implemented acquisition functions.

### Arguments

| Argument              | Description                                   |
| --------------------- | --------------------------------------------- |
| `--dataset`           | Dataset (`mnist`, `sst`)                      |
| `--experiment_folder` | Trained experiment directory                  |
| `--acq_fnc`           | Acquisition function (`DV`, `DD`)             |
| `--approx_method`     | Approximation method (`mean`, `MC`)           |
| `--MC_samples`        | Required if approximation method is MC. Number of Monte Carlo samples when using `MC` |

### Examples

Deterministic approximation:

```bash
python main_sensor_placement.py \
    --dataset mnist \
    --experiment_folder 2026-06-03_17-35-17_417f3547 \
    --acq_fnc DV \
    --approx_method mean
```

Monte Carlo approximation:

```bash
python main_sensor_placement.py \
    --dataset mnist \
    --experiment_folder 2026-06-03_17-35-17_417f3547 \
    --acq_fnc DV \
    --approx_method MC \
    --MC_samples 10
```

## Mapping Between Paper and Code

The acquisition methods reported in the paper correspond to the following command-line settings:

| Paper Name | Configuration        |
| ---------- | -------------------- |
| DV         | `--K 1 --acq_fnc DV` |
| MDV        | `--K 2 --acq_fnc DV` |
| MDD        | `--K 2 --acq_fnc DD` |

## Reproducing Paper Results

1. Train the desired model using the corresponding value of `K`.
2. Evaluate the trained model.
3. Run sensor placement experiments using the acquisition function associated with the method reported in the paper.

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{eksen2026sensor,
  title = {Sensor Placement with Neural Processes by Mixture Component Disagreement},
  author = {Eksen, Feyza and Oehmcke, Stefan and Lüdtke, Stefan},
  booktitle = {European Conference on Machine Learning and Principles and Practice of Knowledge Discovery in Databases},
  publisher = {Springer},
  year = {2026}
}
```

## License

This project is licensed under the MIT License.