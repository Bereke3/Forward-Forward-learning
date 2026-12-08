import torch

from src.data.datasets import split_indices, stratified_subset_indices
from src.data.negative_sampling import encode_labels, sample_wrong_labels


def test_split_is_disjoint_and_reproducible():
    train, validation = split_indices(60_000, 10_000, 42)
    assert len(train) == 50_000
    assert len(validation) == 10_000
    assert len(set(train) & set(validation)) == 0
    assert (train, validation) == split_indices(60_000, 10_000, 42)


def test_negative_labels_are_always_wrong_and_reproducible():
    labels = torch.arange(1000) % 10
    first = sample_wrong_labels(labels, generator=torch.Generator().manual_seed(7))
    second = sample_wrong_labels(labels, generator=torch.Generator().manual_seed(7))
    assert torch.equal(first, second)
    assert torch.all(first != labels)
    assert torch.all((first >= 0) & (first < 10))


def test_label_encoding_dimensions():
    encoded = encode_labels(torch.zeros(4, 1, 28, 28), torch.tensor([0, 1, 8, 9]))
    assert encoded.shape == (4, 794)
    assert torch.all(encoded[:, 784:].sum(dim=1) == 1)


def test_stratified_subsets_are_nested_and_disjoint_from_validation():
    targets = torch.tensor([index % 10 for index in range(1000)])
    train, validation = split_indices(1000, 200, 42)
    small = stratified_subset_indices(train, targets, 0.1, 42)
    large = stratified_subset_indices(train, targets, 0.5, 42)
    assert set(small) <= set(large) <= set(train)
    assert not set(large) & set(validation)
    counts = torch.bincount(targets[small], minlength=10)
    assert counts.max() - counts.min() <= 2

