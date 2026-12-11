"""Official train/test sets and stable train/validation/subset splits."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


DATASETS = {
    "MNIST": (datasets.MNIST, (0.1307,), (0.3081,)),
    "FashionMNIST": (datasets.FashionMNIST, (0.2860,), (0.3530,)),
}


def image_transform(name: str):
    _, mean, std = DATASETS[name]
    return transforms.Compose((transforms.ToTensor(), transforms.Normalize(mean, std)))


def split_indices(size: int, validation_size: int, seed: int) -> tuple[list[int], list[int]]:
    if not 0 < validation_size < size:
        raise ValueError("validation_size must be between zero and training set size")
    order = torch.randperm(size, generator=torch.Generator().manual_seed(seed)).tolist()
    return order[validation_size:], order[:validation_size]


def stratified_subset_indices(
    train_ids: list[int], targets: torch.Tensor, fraction: float, seed: int
) -> list[int]:
    """Class-wise nested subsets: a smaller fraction is contained in a larger one."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if fraction == 1:
        return train_ids
    selected = []
    for label in torch.unique(targets).tolist():
        group = [index for index in train_ids if int(targets[index]) == label]
        order = torch.randperm(len(group), generator=torch.Generator().manual_seed(seed + label + 100))
        count = max(1, round(len(group) * fraction))
        selected.extend(group[index] for index in order[:count].tolist())
    return selected


def make_loaders(config: dict, seed: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    dataset_class = DATASETS[config["name"]][0]
    transform = image_transform(config["name"])
    root = Path(config["root"])
    train_set = dataset_class(root=root, train=True, download=True, transform=transform)
    test_set = dataset_class(root=root, train=False, download=True, transform=transform)
    train_ids, val_ids = split_indices(len(train_set), config["validation_size"], seed)
    train_ids = stratified_subset_indices(train_ids, train_set.targets,
                                          config.get("train_fraction", 1.0), seed)
    common = {"batch_size": config["batch_size"], "num_workers": config.get("num_workers", 0)}
    train = DataLoader(
        Subset(train_set, train_ids), shuffle=True,
        generator=torch.Generator().manual_seed(seed + 1), **common
    )
    validation = DataLoader(Subset(train_set, val_ids), shuffle=False, **common)
    test = DataLoader(test_set, shuffle=False, **common)
    return train, validation, test


def make_mnist_loaders(config: dict, seed: int) -> tuple[DataLoader, DataLoader, DataLoader]:
    return make_loaders({**config, "name": "MNIST"}, seed)


def make_test_loader(config: dict, batch_size: int | None = None) -> DataLoader:
    test_set = DATASETS[config["name"]][0](
        root=Path(config["root"]), train=False, download=True,
        transform=image_transform(config["name"])
    )
    return DataLoader(test_set, batch_size=batch_size or config["batch_size"],
                      num_workers=config.get("num_workers", 0), shuffle=False)


def make_mnist_test_loader(config: dict, batch_size: int | None = None) -> DataLoader:
    return make_test_loader({**config, "name": "MNIST"}, batch_size)
