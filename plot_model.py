import torch
import torch.nn as nn
from torchviz import make_dot

# 1. Define your baseline model
model = nn.Sequential(
    nn.Flatten(start_dim=1, end_dim=-1),
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

dummy_input = torch.randn(1, 1, 28, 28)
output = model(dummy_input)
dot = make_dot(output, params=dict(model.named_parameters()))

# 2. Print the raw Graphviz source code instead of rendering!
print(dot.source)