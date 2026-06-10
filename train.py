import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import snntorch as snn
from snntorch import surrogate
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

##Parameters##
batch_size = 128
num_epochs = 20
lr = 1e-4           # learning rate
num_steps = 25      # number of time steps to simulate per sample
beta = 0.95         # membrane decay rate of the LIF neuron --> In snntorch beta refers to the LIF neuron parameter!
slope = 25          # steepness of the surrogate gradient (our ß)
num_inputs = 28*28  # neurons of input layer
num_hidden = 128    # neurons of hidden layer
num_outputs = 10    # neurons of output layer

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
class SNN(nn.Module):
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


##Evaluation loop definition##
def evaluate(model, loader):
    # model.eval()  #switches the model to eval mode (not needed here) --> Important for layers like droput
                    #or batch normalisation 
    correct = 0
    total = 0
    test_loss = 0.0
    
    with torch.no_grad():               #Disables gradients computation = saves memory
        for data, targets in loader:
            
            #Flattening data and passing to device
            data = data.view(data.size(0), -1).to(device)
            targets = targets.to(device)
            
            #Forward pass
            spk_rec, mem_rec = model(data)
            
            #Calculate loss
            loss = sum(loss_function(mem_rec[step], targets) for step in range(num_steps)) / num_steps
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
loss_function = nn.CrossEntropyLoss()

# Outer training loop
for epoch in range(num_epochs):
    model.train()       # Calling the model BEFORE the iteration (tut calls on every batch --> redundant)
    train_loss = 0.0
    
    # Minibatch training loop
    for data, targets in train_loader:
        data = data.view(data.size(0), -1).to(device) # Data is flattened before being sent to the device (tut sends, later flattens)
        targets = targets.to(device)
        
        # forward pass
        spk_rec, mem_rec = model(data)
        
        #initialize the loss and sum over time
        #loss = torch.zeros((1), dtype=dtype, device=device)
        #for step in range(num_steps):
        #    loss += loss(mem_rec[step], targets)
        # Alternative:
        loss = sum(loss_function(mem_rec[step], targets) for step in range(num_steps)) / num_steps
        
        # Gradient calculation and weight update
        optimizer.zero_grad()   #clear previously stored gradients
        loss.backward()         #calculate new gradients
        optimizer.step()        #update weights
        
        # Store loss history for future averaging (for average loss per epoch)
        train_loss += loss.item()
    
    train_loss_avg = train_loss / len(train_loader)
    test_loss_avg, test_acc = evaluate(model, test_loader)
    print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss_avg:.4f} | Test Loss: {test_loss_avg:.4f} | Test Acc: {test_acc:.4f}")

