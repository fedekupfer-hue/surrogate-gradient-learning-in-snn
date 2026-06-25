import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import snntorch as snn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tonic
import tonic.transforms as transforms
import snntorch.functional as SF
#from snntorch import surrogate

#Paramters
batch_size  = 128
num_epochs  = 50
lr          = 1e-4
#num_steps   = 25
beta_lif    = 0.95      # LIF membrane decay — snntorch calls this beta, NOT our steepness β!
num_inputs  = 700
num_hidden  = 256
num_outputs = 20
normalization_mode = "peak"

#CONVERGENCE_THRESHOLD = 0.85
#BASELINE = 0.01 #constant to prevent vanishing gradients

## Custom normalized surrogate gradients ##
class NormalizedSurrogate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, slope, surrogate_shape, normalization_mode):
        ctx.save_for_backward(input_)
        ctx.slope = float(slope)
        ctx.surrogate_shape = surrogate_shape
        ctx.normalization_mode = normalization_mode

        # Forward pass stays hard/binary
        return (input_ > 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        (input_,) = ctx.saved_tensors
        slope = ctx.slope

        # Choose raw surrogate derivative
        if ctx.surrogate_shape == "fast_sigmoid":
            # g(x) = 1 / (1 + slope * |x|)^2
            grad = 1.0 / (1.0 + slope * input_.abs()).pow(2)

            if ctx.normalization_mode == "peak":
                scale = 1.0          # peak already 1
            elif ctx.normalization_mode == "auc":
                scale = slope / 2.0  # AUC(raw) = 2/slope
            else:
                raise ValueError("normalization_mode must be 'peak' or 'auc'")

        elif ctx.surrogate_shape == "triangular":
            # g(x) = max(0, 1 - slope * |x|)
            grad = torch.clamp(1.0 - slope * input_.abs(), min=0.0)

            if ctx.normalization_mode == "peak":
                scale = 1.0          # peak already 1
            elif ctx.normalization_mode == "auc":
                scale = slope        # AUC(raw) = 1/slope
            else:
                raise ValueError("normalization_mode must be 'peak' or 'auc'")

        else:
            raise ValueError("surrogate_shape must be 'fast_sigmoid' or 'triangular'")

        return grad_output * scale * grad, None, None, None


def normalized_surrogate(slope=25, surrogate_shape="fast_sigmoid", normalization_mode="peak"):
    def inner(input_):
        return NormalizedSurrogate.apply(
            input_,
            slope,
            surrogate_shape,
            normalization_mode
        )
    return inner

# Load SHD Dataset
frame_transform = transforms.Compose([
    tonic.transforms.ToFrame(
        sensor_size=tonic.datasets.SHD.sensor_size,
        n_time_bins=100
    ),
    torch.as_tensor
])

train_set = tonic.datasets.SHD(save_to="data/shd", train=True,  transform=frame_transform)
test_set  = tonic.datasets.SHD(save_to="data/shd", train=False, transform=frame_transform)

train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False)


##SNN architecture##

# Define Network
class SNN(nn.Module):
    def __init__(self, slope, surrogate_shape):
        super().__init__()

        spike_grad = normalized_surrogate(
            slope=slope,
            surrogate_shape=surrogate_shape,
            normalization_mode=normalization_mode
        )

        # Initialize layers with selected normalized surrogate gradient
        self.fc1 = nn.Linear(num_inputs, num_hidden)
        self.lif1 = snn.Leaky(beta=beta_lif, spike_grad=spike_grad)
        self.fc2 = nn.Linear(num_hidden, num_outputs)
        self.lif2 = snn.Leaky(beta=beta_lif, spike_grad=spike_grad)
    

    def forward(self, x):
        #print("x shape:", x.shape)
        x = x.view(x.size(0), 100, 700)
        x = x.permute(1, 0, 2)        # change to → (num_steps, batch_size, 700)
        x = x.float()                 # Tonic gives uint8 spikes, model needs float

        # Initialize hidden states at t=0
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        # Record the final layer
        spk2_rec = []
        mem2_rec = []

        for step_input in x:
            cur1 = self.fc1(step_input) # step_input: (batch_size, 700)
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            spk2_rec.append(spk2)
            mem2_rec.append(mem2)

        return torch.stack(spk2_rec, dim=0), torch.stack(mem2_rec, dim=0) 
        #The output tensor has at each time step spk2  the shape(batch_size,10). After stacking 25 of them along
        #dim=0 you get a tensor of shape (num_steps, batch_size, 10) with dim 0 time, dim 1 batch, and dim 2 is 10 output classes


##Evaluation loop definition##
def evaluate(model, loader):
    model.eval()  #switches the model to eval mode (not needed here) --> Important for layers like droput
                    #or batch normalisation 
    correct = 0
    total = 0
    test_loss = 0.0
    
    with torch.no_grad():               #Disables gradients computation = saves memory
        for data, targets in loader:
            
            #Flattening data and passing to device
            data = data.view(data.size(0), -1).to(device)
            targets = targets.long().to(device)
            
            #Forward pass
            spk_rec, _ = model(data)
            
            #Calculate loss
            loss = loss_function(spk_rec, targets)
            test_loss += loss.item()
            
            #Calculate accuradcy
            spike_count = spk_rec.sum(dim=0)                #sum of spikes across all time steps
            predicted = spike_count.argmax(dim=1)           #neuron of the batch that fired the most
            correct += (predicted == targets).sum().item()  #compare prediction to label
            total += targets.size(0)
    
    avg_loss = test_loss / len(loader)
    accuracy = correct / total
    return avg_loss, accuracy


#Experiment grid
SLOPES = [1,5,25]
SURROGATE_SHAPES = ["fast_sigmoid", "triangular"]
SEEDS = [0,1,2,3,4]

device = (
    torch.device("cuda")
    if torch.cuda.is_available()
    else torch.device("mps")
    if torch.backends.mps.is_available()
    else torch.device("cpu")
)

loss_function = SF.ce_count_loss()


# ─────────────────────────────────────────────
# TRAIN ONE RUN
# ─────────────────────────────────────────────
def train_one(surrogate_shape, slope, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = SNN(slope=slope,surrogate_shape=surrogate_shape).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=lr,betas=(0.9, 0.999)) 

    history = {"train_loss": [], "test_loss": [], "test_acc": [], "spike_rate": []}
    #convergence_epoch = None

    print("\nRunning experiment:")

    for epoch in range(num_epochs):

        model.train()
        train_loss = 0.0

        for data, targets in train_loader:

            data = data.view(data.size(0), -1).to(device)
            targets = targets.long().to(device)

            spk_rec, mem_rec = model(data)

            loss = loss_function(spk_rec, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss_avg = train_loss / len(train_loader)

        test_loss_avg, test_acc = evaluate(
            model,
            test_loader
        )

        history["train_loss"].append(train_loss_avg)
        history["test_loss"].append(test_loss_avg)
        history["test_acc"].append(test_acc)

        print(
            f"[{surrogate_shape} | beta={slope} | seed={seed}] "
            f"Epoch {epoch+1:02d}/{num_epochs} | "
            f"Train Loss: {train_loss_avg:.4f} | "
            f"Test Loss: {test_loss_avg:.4f} | "
            f"Test Acc: {test_acc:.4f}"
        )

    return history


# ─────────────────────────────────────────────
# RUN ALL EXPERIMENTS
# 2 surrogates x 3 slopes x 3 seeds = 18 runs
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

for surrogate_name in ["fast_sigmoid", "triangular"]:
    for slope in SLOPES:
        for seed in SEEDS:
            history, conv_epoch = train_one(surrogate_name, slope, seed)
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
fig.suptitle("Cross-Family Comparison at Matched beta Values", fontsize=13)

ax = axes[0]
ax.errorbar(fs_final["slope"], fs_final["test_acc_mean"],
            yerr=fs_final["test_acc_std"],
            color=fs_color, marker="o", linewidth=2, capsize=4, label="Fast Sigmoid")
ax.errorbar(pl_final["slope"], pl_final["test_acc_mean"],
            yerr=pl_final["test_acc_std"],
            color=pl_color, marker="s", linewidth=2, capsize=4, linestyle="--",
            label="Piecewise Linear")
ax.set_xscale("log")
ax.set_xlabel("beta (log scale)")
ax.set_ylabel("Test Accuracy")
ax.set_title("Accuracy vs beta")
ax.legend()
ax.grid(alpha=0.3)

ax = axes[1]
ax.plot(fs_final["slope"], fs_final["test_acc_std"],
        color=fs_color, marker="o", linewidth=2, label="Fast Sigmoid")
ax.plot(pl_final["slope"], pl_final["test_acc_std"],
        color=pl_color, marker="s", linewidth=2, linestyle="--", label="Piecewise Linear")
ax.set_xscale("log")
ax.set_xlabel("beta (log scale)")
ax.set_ylabel("Std of Test Accuracy across seeds")
ax.set_title("Instability vs beta")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("plot_accuracy_instability.png", dpi=150, bbox_inches="tight")
plt.show()

# ─────────────────────────────────────────────
# PLOT 2 — Loss curves for each β, both families
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle("Loss Curves at Matched beta Values", fontsize=13)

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
    ax.set_title(f"beta = {slope}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test Loss")
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("plot_loss_curves.png", dpi=150, bbox_inches="tight")
plt.show()

print("All plots saved.")