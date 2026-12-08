"""Load and validate the small initial experiment configuration."""

from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    for section in ("experiment", "dataset", "model", "training", "forward_forward", "evaluation"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Missing configuration section: {section}")
    if config["dataset"].get("name") not in ("MNIST", "FashionMNIST"):
        raise ValueError("dataset.name must be MNIST or FashionMNIST")
    fraction = config["dataset"].get("train_fraction", 1.0)
    if not isinstance(fraction, (int, float)) or not 0 < fraction <= 1:
        raise ValueError("dataset.train_fraction must be in (0, 1]")
    widths = config["model"].get("hidden_dims")
    if not isinstance(widths, list) or not widths or any(type(n) is not int or n <= 0 for n in widths):
        raise ValueError("model.hidden_dims must be a nonempty list of positive integers")
    for section, key in (("dataset", "batch_size"), ("training", "epochs")):
        value = config[section].get(key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{section}.{key} must be a positive integer")
    if config["training"].get("learning_rate", 0) <= 0:
        raise ValueError("training.learning_rate must be positive")
    if config["forward_forward"].get("negative_samples") != 1:
        raise ValueError("The initial FF implementation supports one negative label per image")
    if config["forward_forward"].get("label_encoding") != "concatenate":
        raise ValueError("The initial FF implementation supports concatenate label encoding")
    return config

