import torch
from torch import nn

from src.evaluation.timing import elapsed_since, start_timer


def train_bp_epoch(model, loader, optimizer, device: torch.device, max_batches: int | None = None) -> dict:
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    examples = 0
    start = start_timer(device)
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()) * len(labels)
        examples += len(labels)
    if not examples:
        raise ValueError("Training loader contained no examples")
    seconds = elapsed_since(start, device)
    return {"training_loss": total_loss / examples, "training_seconds": seconds,
            "training_samples_per_second": examples / seconds}

