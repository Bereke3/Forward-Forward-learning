"""A single layer with its own local objective and optimizer."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class FFLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, threshold: float, learning_rate: float):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.threshold = threshold
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # Unit RMS keeps the scale of the local goodness comparable across widths.
        normalized = F.normalize(inputs, p=2, dim=1) * math.sqrt(inputs.shape[1])
        return F.relu(self.linear(normalized))

    @staticmethod
    def goodness(activations: torch.Tensor) -> torch.Tensor:
        return activations.square().mean(dim=1)

    def local_loss(self, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
        return (
            F.softplus(self.threshold - self.goodness(positive))
            + F.softplus(self.goodness(negative) - self.threshold)
        ).mean()

    def train_step(self, positive_input: torch.Tensor, negative_input: torch.Tensor) -> float:
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.local_loss(self(positive_input), self(negative_input))
        loss.backward()
        self.optimizer.step()
        return float(loss.detach())

