import json

import torch
from torch.utils.data import DataLoader, TensorDataset

import run


def test_best_checkpoint_is_restored_before_test(tmp_path, monkeypatch):
    loader = DataLoader(
        TensorDataset(torch.randn(8, 1, 28, 28), torch.arange(8) % 10), batch_size=4
    )
    config = {
        "experiment": {"name": "checkpoint_test", "seed": 42},
        "model": {"hidden_dims": [8]},
        "training": {"epochs": 2, "learning_rate": 0.01},
        "forward_forward": {"threshold": 0.5},
        "evaluation": {"output_dir": str(tmp_path)},
    }
    snapshots = []

    def fake_evaluate(model, _loader, _device, _max_batches):
        snapshots.append({name: value.detach().clone() for name, value in model.state_dict().items()})
        return {"accuracy": [0.8, 0.7, 0.5][len(snapshots) - 1], "macro_f1": 0.5}

    monkeypatch.setattr(run, "evaluate", fake_evaluate)
    summary = run.run_one("backprop", config, (loader, loader, loader), torch.device("cpu"))
    assert summary["best_epoch"] == 1
    assert len(snapshots) == 3
    assert all(torch.equal(snapshots[0][name], snapshots[2][name]) for name in snapshots[0])
    assert any(not torch.equal(snapshots[0][name], snapshots[1][name]) for name in snapshots[0])
    assert (tmp_path / "checkpoints" / "backprop_checkpoint_test_seed42_best.pt").exists()


def test_seed_aggregation_uses_sample_standard_deviation(tmp_path):
    (tmp_path / "metrics").mkdir()
    summaries = [
        {"algorithm": "backprop", "seed": seed, "test": {"accuracy": acc, "macro_f1": acc},
         "best_validation": {"accuracy": acc}, "total_training_seconds": 10.0,
         "best_epoch": 2}
        for seed, acc in ((42, 0.8), (123, 0.9))
    ]
    path = run.summarize_runs(summaries, tmp_path, "experiment")
    data = json.loads(path.read_text())
    accuracy = data["algorithms"]["backprop"]["metrics"]["test_accuracy"]
    assert abs(accuracy["mean"] - 0.85) < 1e-10
    assert abs(accuracy["std"] - 0.070710678) < 1e-6

