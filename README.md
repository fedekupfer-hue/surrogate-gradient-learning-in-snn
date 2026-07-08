# Surrogate Gradient Robustness in Spiking Neural Networks

## 1. Project Summary

This project investigates the robustness of surrogate gradient functions used to train spiking neural networks (SNNs) via backpropagation. We ask whether classification performance remains stable across a wide range of slope values (β), and whether this robustness depends on the choice of surrogate shape. We train a single feedforward SNN using two surrogate gradient functions — fast sigmoid and triangular (piecewise linear) — across a sweep of seven β values (1, 5, 10, 25, 50, 100, 200), evaluated on both the MNIST and Spiking Heidelberg Digits (SHD) datasets.

---

## 2. Repository Structure

```
.
├── Baselines/
│   ├── Baseline_MNIST.py        # Baseline training run on MNIST (β=25, fast sigmoid)
│   └── Baseline_SHD.py          # Baseline training run on SHD (β=25, fast sigmoid)
│                                #   includes a normalization check function
├── Experiments/
│   ├── Comparison_MNIST.py      # Full sweep experiment on MNIST
│   ├── Comparison_SHD.py        # Full sweep experiment on SHD
│   └── Plotting.py              # Generates figures from a saved results CSV
├── results/                     # Auto-generated; timestamped CSV files from each run
├── plots/                       # Auto-generated; one subfolder per results file
├── requirements.txt
└── README.md
```

> `results/` and `plots/` are created automatically when the scripts are run. They are not tracked by version control.

---

## 3. How to Run

### Requirements

- **Python 3.11.9** — required. Python 3.12+ may not be fully compatible with `snntorch`.
- Dependencies are listed in `requirements.txt`.

### Setting up the environment

```bash
# Create and activate a virtual environment
python3.11 -m venv venv

# On Linux/macOS:
source venv/bin/activate

# On Windows (cmd):
venv\Scripts\activate.bat

# Install dependencies
pip install -r requirements.txt
```

### Running the baseline

The baseline scripts train the model with a single configuration (β=25, fast sigmoid, peak normalization) and are useful for verifying the setup before running the full sweep.

```bash
python Baselines/Baseline_MNIST.py
python Baselines/Baseline_SHD.py
```

`Baseline_SHD.py` also includes a normalization check that prints a summary table confirming that both peak and AUC normalization are applied correctly across surrogate shapes.

### Running the full sweep experiments

The comparison scripts run the complete sweep: 2 surrogate functions × 7 slope values × 5 random seeds = **70 training runs per dataset**, each for 50 epochs. Results are saved automatically as a timestamped CSV under `results/`.

```bash
python Experiments/Comparison_MNIST.py
python Experiments/Comparison_SHD.py
```

> ⚠️ **Expected runtime:** A single training run (one function, one slope, one seed, 50 epochs) takes approximately 1.5 hours on a standard laptop CPU. Running the full sweep locally (~70 runs) is therefore not practical. **We strongly recommend running these scripts on Google Colab with GPU acceleration**, which reduces runtime significantly. Upload the scripts to a Colab notebook cell using `!python Comparison_SHD.py`, or adapt them into notebook cells directly. Make sure to mount Google Drive if you want results to persist after the session ends.

### Generating figures

Once you have a results CSV, pass its path to `Plotting.py`. The script generates three figures and saves them in a subfolder under `plots/` named after the results file.

```bash
# Edit the path variable at the top of Plotting.py to point to your results file:
# results_path = "results/<your_timestamped_file>.csv"

python Experiments/Plotting.py
```

**Figures produced:**

1. **Final accuracy vs. slope** — one curve per surrogate function
2. **Accuracy vs. epoch** — one subplot per surrogate, all slopes overlaid
3. **Standard deviation of accuracy vs. slope** — both surrogates on the same axes

All figures are saved as `.png` files under `plots/<results_filename>/`.

---

## 4. Author Contributions

_To be completed._

---

## 5. Documentation of LLM Usage

We used **Claude (Anthropic)** to support the overall structure of the project and to assist in writing the code. All generated code and results were reviewed and validated by the team. The authors are responsible for the understanding and correctness of all work presented in this project.
