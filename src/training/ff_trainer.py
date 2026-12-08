import torch

from src.data.negative_sampling import create_negative_samples, create_positive_samples
from src.evaluation.timing import elapsed_since, start_timer


def train_ff_epoch(
    model, loader, device: torch.device, generator: torch.Generator,
    max_batches: int | None = None,
) -> dict:
    model.train()
    total_loss = 0.0
    examples = 0
    start = start_timer(device)
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images, labels = images.to(device), labels.to(device)
        positive = create_positive_samples(images, labels)
        negative = create_negative_samples(images, labels, generator)
        loss = model.train_step(positive, negative)
        total_loss += loss * len(labels)
        examples += len(labels)
    if not examples:
        raise ValueError("Training loader contained no examples")
    seconds = elapsed_since(start, device)
    return {"training_loss": total_loss / examples, "training_seconds": seconds,
            "training_samples_per_second": examples / seconds}

