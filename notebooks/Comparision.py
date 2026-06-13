import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import snntorch as snn
from snntorch import surrogate
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# FIXED PARAMETERS
# ─────────────────────────────────────────────
batch_size  = 128
num_epochs  = 20
lr          = 1e-4
num_steps   = 25
beta_lif    = 0.95      # LIF membrane decay — snntorch calls this beta, NOT our steepness β!
num_inputs  = 28 * 28
num_hidden  = 128
num_outputs = 10

CONVERGENCE_THRESHOLD = 0.85

# ─────────────────────────────────────────────
# EXPERIMENT GRID
# ─────────────────────────────────────────────
SLOPES = [1, 25, 200]
SEEDS  = [0, 1, 2]

# ─────────────────────────────────────────────
# CUSTOM PIECEWISE LINEAR SURROGATE
# Peak = 1.0 at x=0 by construction: max(0, 1 - slope*|x|)
# Small baseline added to avoid vanishing gradients far from threshold
# as suggested by the professor.
# Normalized so peak is exactly 1.0: (clamp + baseline) / (1 + baseline)
# ─────────────────────────────────────────────
BASELINE = 0.01

class PiecewiseLinearSurrogate(torch.autograd.Function):
    slope = 25  # overwritten per run

    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return (input > 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        grad = torch.clamp(1 - PiecewiseLinearSurrogate.slope * torch.abs(input), min=0)
        grad = (grad + BASELINE) / (1.0 + BASELINE)  # normalize peak to 1.0
        return grad_output * grad

def make_piecewise_linear(slope):
    PiecewiseLinearSurrogate.slope = slope
    return PiecewiseLinearSurrogate.apply

# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_set = datasets.MNIST(root='data', train=True,  download=True, transform=transform)
test_set  = datasets.MNIST(root='data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False)

# ─────────────────────────────────────────────
# MODEL — one hidden LIF layer
# ─────────────────────────────────────────────
class SNN(nn.Module):
    def __init__(self, spike_grad):
        super().__init__()
        self.fc1  = nn.Linear(num_inputs, num_hidden)
        self.lif1 = snn.Leaky(beta=beta_lif, spike_grad=spike_grad)
        self.fc2  = nn.Linear(num_hidden, num_outputs)
        self.lif2 = snn.Leaky(beta=beta_lif, spike_grad=spike_grad)

    def forward(self, x):
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        spk2_rec, mem2_rec, spk1_rec = [], [], []

        for _ in range(num_steps):
            cur1 = self.fc1(x)
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            spk2_rec.append(spk2)
            mem2_rec.append(mem2)
            spk1_rec.append(spk1)

        return (
            torch.stack(spk2_rec, dim=0),
            torch.stack(mem2_rec, dim=0),
            torch.stack(spk1_rec, dim=0)
        )

# ─────────────────────────────────────────────
# EVALUATE
# ─────────────────────────────────────────────
def evaluate(model, loader, loss_fn, device):
    correct    = 0
    total      = 0
    test_loss  = 0.0
    spike_rate = 0.0

    with torch.no_grad():
        for data, targets in loader:
            data    = data.view(data.size(0), -1).to(device)
            targets = targets.to(device)

            spk_rec, mem_rec, spk1_rec = model(data)

            loss = sum(loss_fn(mem_rec[t], targets) for t in range(num_steps)) / num_steps
            test_loss  += loss.item()
            predicted   = spk_rec.sum(dim=0).argmax(dim=1)
            correct    += (predicted == targets).sum().item()
            total      += targets.size(0)
            spike_rate += spk1_rec.mean().item()

    return (
        test_loss  / len(loader),
        correct    / total,
        spike_rate / len(loader)
    )

# ─────────────────────────────────────────────
# TRAIN ONE RUN
# ─────────────────────────────────────────────
def train_one(surrogate_name, slope, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)

    if surrogate_name == "fast_sigmoid":
        # peak already 1.0 at x=0: 1/(1+0)^2 = 1
        spike_grad = surrogate.fast_sigmoid(slope=slope)
    else:
        # custom piecewise linear with baseline and normalized peak
        spike_grad = make_piecewise_linear(slope)

    model     = SNN(spike_grad=spike_grad).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    loss_fn   = nn.CrossEntropyLoss()

    history = {"train_loss": [], "test_loss": [], "test_acc": [], "spike_rate": []}
    convergence_epoch = None

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for data, targets in train_loader:
            data    = data.view(data.size(0), -1).to(device)
            targets = targets.to(device)

            spk_rec, mem_rec, _ = model(data)
            loss = sum(loss_fn(mem_rec[t], targets) for t in range(num_steps)) / num_steps

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss_avg              = train_loss / len(train_loader)
        test_loss_avg, test_acc, sr = evaluate(model, test_loader, loss_fn, device)

        history["train_loss"].append(train_loss_avg)
        history["test_loss"].append(test_loss_avg)
        history["test_acc"].append(test_acc)
        history["spike_rate"].append(sr)

        if convergence_epoch is None and test_acc >= CONVERGENCE_THRESHOLD:
            convergence_epoch = epoch + 1

        print(f"  [{surrogate_name} | β={slope:>3} | seed={seed}] "
              f"Epoch {epoch+1:02d}/{num_epochs} | "
              f"Train Loss: {train_loss_avg:.4f} | "
              f"Test Loss: {test_loss_avg:.4f} | "
              f"Test Acc: {test_acc:.4f} | "
              f"Spike Rate: {sr:.4f}")

    return history, convergence_epoch

# ─────────────────────────────────────────────
# RUN ALL EXPERIMENTS
# 2 surrogates x 4 slopes x 4 seeds = 32 runs
# ─────────────────────────────────────────────
device = (
    torch.device("cuda") if torch.cuda.is_available() else
    torch.device("mps")  if torch.backends.mps.is_available() else
    torch.device("cpu")
)
print(f"Using device: {device}")
print(f"Total runs: 2 surrogates x {len(SLOPES)} slopes x {len(SEEDS)} seeds = "
      f"{2*len(SLOPES)*len(SEEDS)} runs\n")

rows = []

for surrogate_name in ["fast_sigmoid", "piecewise_linear"]:
    for slope in SLOPES:
        for seed in SEEDS:
            history, conv_epoch = train_one(surrogate_name, slope, seed, device)
            for epoch_idx in range(num_epochs):
                rows.append({
                    "surrogate":         surrogate_name,
                    "slope":             slope,
                    "seed":              seed,
                    "epoch":             epoch_idx + 1,
                    "train_loss":        history["train_loss"][epoch_idx],
                    "test_loss":         history["test_loss"][epoch_idx],
                    "test_acc":          history["test_acc"][epoch_idx],
                    "spike_rate":        history["spike_rate"][epoch_idx],
                    "convergence_epoch": conv_epoch,
                })

df = pd.DataFrame(rows)
df.to_csv("results.csv", index=False)
print("\nResults saved to results.csv")

# ─────────────────────────────────────────────
# AGGREGATE
# ─────────────────────────────────────────────
agg = (
    df.groupby(["surrogate", "slope", "epoch"])
    .agg(
        train_loss_mean=("train_loss", "mean"),
        test_loss_mean =("test_loss",  "mean"),
        test_acc_mean  =("test_acc",   "mean"),
        test_acc_std   =("test_acc",   "std"),
        spike_rate_mean=("spike_rate", "mean"),
    )
    .reset_index()
)

final    = agg[agg["epoch"] == num_epochs].copy()
fs_final = final[final["surrogate"] == "fast_sigmoid"]
pl_final = final[final["surrogate"] == "piecewise_linear"]

fs_color = "#1D9E75"
pl_color = "#534AB7"

# ─────────────────────────────────────────────
# PLOT 1 — Accuracy vs β + Instability vs β
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Cross-Family Comparison at Matched β Values", fontsize=13)

ax = axes[0]
ax.errorbar(fs_final["slope"], fs_final["test_acc_mean"],
            yerr=fs_final["test_acc_std"],
            color=fs_color, marker="o", linewidth=2, capsize=4, label="Fast Sigmoid")
ax.errorbar(pl_final["slope"], pl_final["test_acc_mean"],
            yerr=pl_final["test_acc_std"],
            color=pl_color, marker="s", linewidth=2, capsize=4, linestyle="--",
            label="Piecewise Linear")
ax.set_xscale("log")
ax.set_xlabel("β (log scale)")
ax.set_ylabel("Test Accuracy")
ax.set_title("Accuracy vs β")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(fs_final["slope"], fs_final["test_acc_std"],
        color=fs_color, marker="o", linewidth=2, label="Fast Sigmoid")
ax.plot(pl_final["slope"], pl_final["test_acc_std"],
        color=pl_color, marker="s", linewidth=2, linestyle="--", label="Piecewise Linear")
ax.set_xscale("log")
ax.set_xlabel("β (log scale)")
ax.set_ylabel("Std of Test Accuracy across seeds")
ax.set_title("Instability vs β")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("plot_accuracy_instability.png", dpi=150, bbox_inches="tight")
plt.show()

# ─────────────────────────────────────────────
# PLOT 2 — Loss curves for each β, both families
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle("Loss Curves at Matched β Values", fontsize=13)

for ax, slope in zip(axes.flat, SLOPES):
    for surrogate_name, color, ls, label in [
        ("fast_sigmoid",     fs_color, "-",  "Fast Sigmoid"),
        ("piecewise_linear", pl_color, "--", "Piecewise Linear"),
    ]:
        s = agg[(agg["surrogate"] == surrogate_name) & (agg["slope"] == slope)]
        ax.plot(s["epoch"], s["test_loss_mean"],
                color=color, linestyle=ls, linewidth=2, label=label)
        ax.fill_between(s["epoch"],
                        s["test_loss_mean"] - s["test_acc_std"],
                        s["test_loss_mean"] + s["test_acc_std"],
                        color=color, alpha=0.15)
    ax.set_title(f"β = {slope}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test Loss")
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("plot_loss_curves.png", dpi=1 50, bbox_inches="tight")
plt.show()

print("All plots saved.")