"""Label-conditioned examples for supervised Forward-Forward."""

import torch
import torch.nn.functional as F


def encode_labels(images: torch.Tensor, labels: torch.Tensor, num_classes: int = 10) -> torch.Tensor:
    flat = images.reshape(images.shape[0], -1)
    if labels.ndim != 1 or labels.shape[0] != flat.shape[0]:
        raise ValueError("Expected one label per image")
    one_hot = F.one_hot(labels.long(), num_classes).to(device=flat.device, dtype=flat.dtype)
    return torch.cat((flat, one_hot), dim=1)


def sample_wrong_labels(
    labels: torch.Tensor, num_classes: int = 10, generator: torch.Generator | None = None
) -> torch.Tensor:
    if num_classes < 2:
        raise ValueError("At least two classes are required")
    # Draw from [0, C-2], then skip the true label. A CPU generator works on CPU, CUDA and MPS.
    offsets = torch.randint(num_classes - 1, labels.shape, generator=generator, device="cpu")
    truth = labels.detach().to("cpu", dtype=torch.long)
    wrong = offsets + (offsets >= truth).long()
    return wrong.to(labels.device)


def create_positive_samples(images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return encode_labels(images, labels)


def create_negative_samples(
    images: torch.Tensor, labels: torch.Tensor, generator: torch.Generator | None = None
) -> torch.Tensor:
    return encode_labels(images, sample_wrong_labels(labels, generator=generator))
