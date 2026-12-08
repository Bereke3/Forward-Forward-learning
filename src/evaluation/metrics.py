"""Shared classification metrics for BP and FF."""

import torch
from sklearn.metrics import accuracy_score, f1_score


@torch.no_grad()
def evaluate(model, loader, device: torch.device, max_batches: int | None = None) -> dict[str, float]:
    model.eval()
    predictions: list[int] = []
    targets: list[int] = []
    for batch_index, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        predicted = model.predict(images.to(device)).cpu().tolist()
        predictions.extend(predicted)
        targets.extend(labels.tolist())
    if not targets:
        raise ValueError("Evaluation loader contained no examples")
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
    }

