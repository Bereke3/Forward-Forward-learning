import time

import torch


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def start_timer(device: torch.device) -> float:
    synchronize(device)
    return time.perf_counter()


def elapsed_since(start: float, device: torch.device) -> float:
    synchronize(device)
    return time.perf_counter() - start

