import torch
from torchviz import make_dot

# Import your actual model and config
from models.MLP import MLP, MLPConfig

# 1. Instantiate YOUR model using the default baseline configuration
config = MLPConfig()
model = MLP(config)

# 2. Create a dummy input tensor matching the MNIST image shape
dummy_input = torch.randn(1, 1, 28, 28)

# 3. Pass the input through your model
output = model(dummy_input)

# 4. Generate the graph code
dot = make_dot(output, params=dict(model.named_parameters()))

# Print the raw Graphviz source code
print(dot.source)