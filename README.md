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
├── results/                     # Contains our pre-generated results CSVs (see Section 5)
├── plots/                       # Contains our pre-generated figures (see Section 5)
├── requirements.txt
└── README.md
└── Technical_Note.md
```

---

## 3. How to Run

### Requirements

- **Python 3.11.9**  was used — Python 3.12+ may not be fully compatible with `snntorch`.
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
## 4. Modifying the Experimental Setup
 
### Normalization function
 
The normalization applied to the surrogate gradients (peak or AUC) can be changed directly in the experiment scripts. Refer to `Baseline_SHD.py` for a normalization check that confirms both methods are applied correctly.
 
### Loss function input: membrane potential vs. spikes
 
The input passed to the loss function can be switched between the **output membrane potential** (`mem_rec`) and the **output spike train** (`spk_rec`). To change this, exactly one of the two lines must be active (uncommented) at a time in each of the two relevant functions:
 
**`evaluate` function (lines 163–165):**
```python
# Calculate loss --> Make sure only one line is commented out: either with mem_rec or spk_rec as input
loss = loss_function(mem_rec, targets)      # loss function with output membrane potential as input
#loss = loss_function(spk_rec, targets)     # loss function with output spikes as input
```
 
**`train_one` function (lines 224–225):** apply the same swap — comment out the active line and uncomment the other.
 
Our main results use `mem_rec` as input. The `spk_rec` variant is provided as an additional experimental condition (see Section 5).
 
---
 
## 5. Pre-generated Results and Figures
 
The `results/` and `plots/` folders already contain our experimental outputs, organized as follows.
 
### Results CSVs (`results/`)
 
| File | Description |
|---|---|
| `MNIST_results_complete.csv` | Full 7-slope sweep on MNIST, loss input: membrane potential (`mem_rec`) |
| `SHD_results_complete.csv` | Full 7-slope sweep on SHD, loss input: membrane potential (`mem_rec`) |
| `MNIST_results_loss_spikes.csv` | Limited sweep on MNIST (β = 1, 5, 25), loss input: spikes (`spk_rec`) |
| `SHD_results_loss_spikes.csv` | Limited sweep on SHD (β = 1, 5, 25), loss input: spikes (`spk_rec`) |
 
### Figure folders (`plots/`)
 
Each folder contains the three plots produced by `Plotting.py` for the corresponding CSV:
 
| Folder | Corresponding results file |
|---|---|
| `MNIST_complete_run/` | `MNIST_results_complete.csv` |
| `SHD_complete_run/` | `SHD_results_complete.csv` |
| `MNIST_loss_spikes/` | `MNIST_results_loss_spikes.csv` |
| `SHD_loss_spikes/` | `SHD_results_loss_spikes.csv` |
 
---

## 6. Author Contributions

**Federica Kupferschmidt** implemented the SNN architecture, training loop, and evaluation functions, and adapted the codebase to support both the MNIST and SHD datasets. She integrated all components into the final codebase, ensured consistency across scripts, and was responsible for repository cleanup and this README.
 
**Emma Penedo** implemented most of the plotting functions and took care of writing the final draft of the technical note.
 
**Paul Lechtape** implemented the surrogate gradient normalization functions and produced the presentation slides.
 
All authors contributed to the project planning and experimental design, ran simulations on their local machines, and jointly reviewed and refined the final presentation, technical note and GitLab repository.


---

## 7. Documentation of LLM Usage

We used **Claude (Anthropic)** to support the overall structure of the project and to assist in writing the code. All generated code and results were reviewed and validated by the team. The authors are responsible for the understanding and correctness of all work presented in this project.
