import torch
from torch import nn

from src.data.negative_sampling import encode_labels
from src.models.ff_layer import FFLayer


class ForwardForwardMLP(nn.Module):
    def __init__(
        self, input_dim: int = 794, hidden_dims: list[int] | None = None,
        num_classes: int = 10, threshold: float = 0.5, learning_rate: float = 0.001,
    ):
        super().__init__()
        widths = hidden_dims if hidden_dims is not None else [256, 256]
        dimensions = [input_dim, *widths]
        self.layers = nn.ModuleList(
            FFLayer(dimensions[i], dimensions[i + 1], threshold, learning_rate)
            for i in range(len(widths))
        )
        self.num_classes = num_classes

    def train_step(self, positive: torch.Tensor, negative: torch.Tensor) -> float:
        losses = []
        for layer in self.layers:
            losses.append(layer.train_step(positive, negative))
            # Propagate with the updated weights; no graph crosses a layer boundary.
            with torch.no_grad():
                positive = layer(positive).detach()
                negative = layer(negative).detach()
        return sum(losses) / len(losses)

    @torch.no_grad()
    def class_scores(self, images: torch.Tensor) -> torch.Tensor:
        batch_size = images.shape[0]
        labels = torch.arange(self.num_classes, device=images.device).repeat(batch_size)
        expanded = images.repeat_interleave(self.num_classes, dim=0)
        activations = encode_labels(expanded, labels, self.num_classes)
        scores = torch.zeros(batch_size * self.num_classes, device=images.device)
        for layer in self.layers:
            activations = layer(activations)
            scores += layer.goodness(activations)
        return scores.reshape(batch_size, self.num_classes)

    def predict(self, images: torch.Tensor) -> torch.Tensor:
        return self.class_scores(images).argmax(dim=1)

