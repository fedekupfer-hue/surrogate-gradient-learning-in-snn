# Surrogate Gradient Experiments for Spiking Neural Networks

## Overview

This repository contains the code used to train and evaluate Spiking Neural Networks (SNNs) using different surrogate gradient functions. It includes:

- **Baseline implementations** using the Fast Sigmoid surrogate gradient.
- **Experimental scripts** that systematically compare different surrogate gradient functions and slope values.
- Support for both the **MNIST** and **Spiking Heidelberg Digits (SHD)** datasets.

---

## Baselines

The `Baselines/` folder contains two reference implementations of the SNN model.

### MNIST Baseline
- Trains an SNN on the **MNIST** dataset.
- Uses the **Fast Sigmoid** surrogate gradient.
- The surrogate gradient slope is fixed to **25**.

### SHD Baseline
- Trains an SNN on the **Spiking Heidelberg Digits (SHD)** dataset.
- Uses the **Fast Sigmoid** surrogate gradient.
- The surrogate gradient slope is fixed to **25**.

These scripts serve as reference implementations against which the experimental results can be compared.

---

## Experiments

The `Experiments/` folder contains the scripts used for the main experiments.

There are two experiment scripts:

- `experiments_shd.py`
- `experiments_mnist.py`

Each script performs an automated parameter sweep over:

- Surrogate gradient function
- Surrogate gradient slope
- Random seed

Specifically, the experiments:

1. Iterate over different surrogate gradient functions (e.g., **Fast Sigmoid**, **Piecewise Linear**).
2. Iterate over a predefined set of slope values.
3. Repeat every configuration using **5 different random seeds**.

This allows a systematic comparison of the influence of the surrogate gradient function and its slope on model performance.

All outputs are automatically saved in the `results/` directory.

---

## Results

The outputs from the experiments are stored in the `results/` folder.

Each experiment configuration (surrogate function × slope × seed) has its corresponding saved results for later analysis.

---

## Installation

It is recommended to create a virtual environment before installing the dependencies.

Install all required packages with:

```bash
pip install -r requirements.txt
```

---

## Running the Code

Each script can be run independently.

### Run a baseline

SHD:

```bash
python Baselines/Baseline_SHD.py
```

MNIST:

```bash
python Baselines/baseline_mnist.py
```

### Run the experiments

SHD experiments:

```bash
python Experiments/Comparison_SHD.py
```

MNIST experiments:

```bash
python Experiments/experiments_mnist.py
```

The experiment scripts automatically iterate through all configured surrogate gradient functions, slope values, and random seeds, saving the corresponding outputs in the `results/` directory.

---

## Datasets

The repository contains implementations for:

- **MNIST**
- **Spiking Heidelberg Digits (SHD)**

Both datasets include:
- A baseline implementation.
- An experimental implementation used for surrogate gradient comparisons.

---

## Summary

- Baseline SNN implementations for **MNIST** and **SHD** using the **Fast Sigmoid** surrogate gradient (slope = 25).
- Experimental framework for comparing multiple surrogate gradient functions and slope values.
- Automatic evaluation across **5 random seeds** for every configuration.
- Results are saved automatically in the `results/` directory.
- All required dependencies are listed in `requirements.txt`.
