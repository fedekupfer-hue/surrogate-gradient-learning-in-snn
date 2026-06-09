import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import snntorch as snn
from snntorch import surrogate
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#Parameters
batch_size = 128
num_epochs = 20
lr = 1e-3           # learning rate
num_steps = 25      # number of time steps to simulate per sample
beta = 0.95         # membrane decay rate of the LIF neuron --> In snntorch beta refers to the LIF neuron parameter!
slope = 25          # steepness of the surrogate gradient (our ß)

num_inputs = 28*28
num_hidden = 1000
num_outputs = 10


##Loading Data##
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))     #this values are the mean and std of the MNIST dataset
])

#Split dataset into train and test set. MNIST already comes pre-split, train=True/False tells which split to load
train_set = datasets.MNIST(root='data', train=True, download=True, transform=transform)
test_set  = datasets.MNIST(root='data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=True)

##SNN architecture##

# Define Network
class Net(nn.Module):
    def __init__(self, slope):
        super().__init__()

        # Initialize surrogate function
        # Extra step (not in the tut) because we don´t want to hardcode it
        spike_grad = surrogate.fast_sigmoid(slope=slope)

        # Initialize layers with fast sigmoid as surrogate
        self.fc1 = nn.Linear(num_inputs, num_hidden)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc2 = nn.Linear(num_hidden, num_outputs)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)
    

    def forward(self, x):

        # Initialize hidden states at t=0
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        # Record the final layer
        spk2_rec = []
        mem2_rec = []

        for step in range(num_steps):
            cur1 = self.fc1(x)
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            spk2_rec.append(spk2)
            mem2_rec.append(mem2)

        return torch.stack(spk2_rec, dim=0), torch.stack(mem2_rec, dim=0) 
        #The output tensor has at each time step spk2  the shape(batch_size,10). After stacking 25 of them along
        #dim=0 you get a tensor of shape (num_steps, batch_size, 10) with dim 0 time, dim 1 batch, and dim 2 is 10 output classes
