import torch

# Tensors Pytorch
my_lsit = [[1, 2, 3], [4, 5, 6]]
tensor = torch.tensor(my_list)
print(tensor)

# Tensor Attributes

my_lsit = [[1, 2, 3], [4, 5, 6]]
tensor = torch.tensor(my_lsit)
print(tensor.shape)
print(tensor.dtype)

# Getting started with tensor operations
# A - Compatible shapes

a = torch.tensor([[1, 1],
                  [2, 2]])


b = torch.tensor([[2, 2],
                  [3, 3]])

print(a + b)

# Incompatible shapes

a = torch.tensor([[1, 1],
                  [2, 2]])


c = torch.tensor([[2, 2, 4],
                  [3, 3, 5]])

print(a + c)

# Element- wise multiplication

a = torch.tensor([[1, 1],
                 [2, 2]])

b = torch.tensor([[2, 2],
                 [3, 3]])

print(a * b)

# Matrix multiplication

a = torch.tensor([[1, 1],
                 [2, 2]])

b = torch.tensor([[2, 2],
                 [3, 3]])

print(a @ b)

# Designing a neurol network

import torch.nn as nn

input_tensor = torch.tensor(
    [[0.3471, 0.4547, -0.2356]])

linear_layer = nn.Linear(
    in_features=3,
    out_features=2
)

output = linear_layer(input_tensor)
print(output)

print(linear_layer.weight)
print(linear_layer.bias)

# Create network with three linear layers
model = Sequential(
    nn.Linear(n_features, 8),
    nn.Linear(8, 4),
    nn.Linear(4, n_classes)
)

# Adding layers with three linear layers

model = nn.Sequential(
    nn.Linear(10, 18),
    nn.Linear(18, 20),
    nn.Linear(20, 5)
)

# Adding layers with three linear layers

# model = nn.Sequential(
#    nn.Linear(10, 18),
#    nn.Linear(18, 20),
#    nn.Linear(20, 5)
# )

# Adding layers with three linear layers

# model = nn.Sequential(
#    nn.Linear(10, 18),
#    nn.Linear(18, 20),
#    nn.Linear(20, 5)
# )

# Adding layers with three linear layers

# model = nn.Sequential(
#    nn.Linear(10, 18),
#    nn.Linear(18, 20),
#    nn.Linear(20, 5)
# )

# Adding layers with three linear layers

# model = nn.Sequential(
#    nn.Linear(10, 18),
#    nn.Linear(18, 20),
#    nn.Linear(20, 5)
# )

# Parameters and model capacity
model = nn.Sequential(nn.Linear(8, 4),
                      nn.Linear(4, 2))

# Using PyTorch
# returns the number of elements in the tensor
total = 0
for parameter in model.parameters():
    total += parameter.numel()
print(total)








