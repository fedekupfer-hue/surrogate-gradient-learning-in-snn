#This script is the same one as train_SHD_first_attempt.py, but the loss function has been changed to use 
#snn.functional.ce_count_loss(). Also, a small change was made to calculate the average loss over samples (targets.size(0)) 
#instead of batches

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

# Normalization check: prove peak-height and AUC normalization

def check_normalization(slope=25):
    x = torch.linspace(-10, 10, 200001)

    results = []

    for surrogate_shape in ["fast_sigmoid", "triangular"]:
        for normalization_mode in ["peak", "auc"]:

            if surrogate_shape == "fast_sigmoid":
                # same raw derivative as in NormalizedSurrogate.backward()
                grad = 1.0 / (1.0 + slope * x.abs()).pow(2)

                if normalization_mode == "peak":
                    scale = 1.0
                elif normalization_mode == "auc":
                    scale = slope / 2.0

            elif surrogate_shape == "triangular":
                # same raw derivative as in NormalizedSurrogate.backward()
                grad = torch.clamp(1.0 - slope * x.abs(), min=0.0)

                if normalization_mode == "peak":
                    scale = 1.0
                elif normalization_mode == "auc":
                    scale = slope

            normalized_grad = scale * grad

            peak_height = normalized_grad.max().item()
            auc = torch.trapz(normalized_grad, x).item()

            results.append({
                "surrogate_shape": surrogate_shape,
                "normalization_mode": normalization_mode,
                "peak_height": peak_height,
                "auc_approx": auc
            })

    results_df = pd.DataFrame(results)
    print("\nNormalization check:")
    print(results_df)

    return results_df

##Parameters##
batch_size = 128
num_epochs = 20
lr = 1e-4           # learning rate
num_steps = 25      # number of time steps to simulate per sample
beta = 0.95         # membrane decay rate of the LIF neuron --> In snntorch beta refers to the LIF neuron parameter!
slope = 25          # steepness of the surrogate gradient (our ß)

surrogate_shape = "fast_sigmoid"   # "fast_sigmoid" or "triangular"
normalization_mode = "peak"        # "peak" or "auc"

num_inputs = 700  # neurons of input layer
num_hidden = 256    # neurons of hidden layer
num_outputs = 20    # neurons of output layer

## Run normalization check after slope is defined
normalization_results = check_normalization(slope=slope)

##Loading Data##
# Tonic delivers events; this transform bins them into a dense tensor
# shape: (num_steps, 700) per sample  ← same as before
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
    def __init__(self, slope):
        super().__init__()

        spike_grad = normalized_surrogate(
            slope=slope,
            surrogate_shape=surrogate_shape,
            normalization_mode=normalization_mode
        )

        # Initialize layers with selected normalized surrogate gradient
        self.fc1 = nn.Linear(num_inputs, num_hidden)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc2 = nn.Linear(num_hidden, num_outputs)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)
    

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


##Training loop##

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
model = SNN(slope=slope).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
loss_function = SF.ce_count_loss()

print("Running experiment:")
print(f"Device: {device}")
print(f"Surrogate shape: {surrogate_shape}")
print(f"Normalization mode: {normalization_mode}")
print(f"Slope / surrogate beta: {slope}")
print(f"LIF membrane beta: {beta}")
print(f"Learning rate: {lr}")
print("-" * 60)

# Outer training loop
for epoch in range(num_epochs):
    model.train()       # Calling the model BEFORE the iteration (tut calls on every batch --> redundant)
    train_loss = 0.0
    
    # Minibatch training loop
    for data, targets in train_loader:
        data = data.view(data.size(0), -1).to(device) # Data is flattened before being sent to the device (tut sends, later flattens)
        targets = targets.long().to(device)
        
        # forward pass
        spk_rec, mem_rec = model(data)
        
        #initialize the loss and sum over time
        #loss = torch.zeros((1), dtype=dtype, device=device)
        #for step in range(num_steps):
        #    loss += loss(mem_rec[step], targets)
        # Alternative:
        loss = loss_function(spk_rec, targets)
        
        # Gradient calculation and weight update
        optimizer.zero_grad()   #clear previously stored gradients
        loss.backward()         #calculate new gradients
        optimizer.step()        #update weights
        
        # Store loss history for future averaging (for average loss per epoch)
        train_loss += loss.item()
    
    train_loss_avg = train_loss / len(train_loader)
    test_loss_avg, test_acc = evaluate(model, test_loader)
    print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss_avg:.4f} | Test Loss: {test_loss_avg:.4f} | Test Acc: {test_acc:.4f}")