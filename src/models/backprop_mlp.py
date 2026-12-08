import torch
from torch import nn


class BackpropMLP(nn.Module):
    def __init__(self, input_dim: int = 784, hidden_dims: list[int] | None = None, num_classes: int = 10):
        super().__init__()
        widths = hidden_dims if hidden_dims is not None else [256, 256]
        layers: list[nn.Module] = []
        previous = input_dim
        for width in widths:
            layers.extend((nn.Linear(previous, width), nn.ReLU()))
            previous = width
        layers.append(nn.Linear(previous, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images.reshape(images.shape[0], -1))

    def predict(self, images: torch.Tensor) -> torch.Tensor:
        return self(images).argmax(dim=1)

