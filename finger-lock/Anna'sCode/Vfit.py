import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

# 1. Load Data
df = pd.read_csv("annacode-v.tsv", sep='\t')
x = df['x'].values
y = df['output 1'].values

# Normalize x for stable training
x_mean, x_std = np.mean(x), np.std(x)
x_norm = (x - x_mean) / x_std

x_t = torch.tensor(x_norm, dtype=torch.float32).view(-1, 1)
y_t = torch.tensor(y, dtype=torch.float32).view(-1, 1)

# 2. Define a Simple Network (1 hidden layer to capture the 'V' shape)
class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.hidden = nn.Linear(1, 10)
        self.relu = nn.ReLU()
        self.output = nn.Linear(10, 1)
        
    def forward(self, x):
        return self.output(self.relu(self.hidden(x)))

model = SimpleNet()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.05)

# 3. Train the Model
epochs = 1500
losses = []

for epoch in range(epochs):
    optimizer.zero_grad()
    outputs = model(x_t)
    loss = criterion(outputs, y_t)
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

# 4. Plot the Results
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Plot Data vs Fit
ax1.scatter(x, y, label='Actual Data', alpha=0.5)
with torch.no_grad():
    y_pred = model(x_t).numpy()
    
# Sort indices so the fit line draws continuously left-to-right
sort_idx = np.argsort(x)
ax1.plot(x[sort_idx], y_pred[sort_idx], color='red', label='Network Fit')
ax1.set_title('Data vs Network Fit')
ax1.set_xlabel('x')
ax1.set_ylabel('output 1')
ax1.legend()

# Plot Loss vs Epoch
ax2.plot(losses, color='blue')
ax2.set_title('Loss vs Epoch')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('MSE Loss')

plt.tight_layout()
plt.show()