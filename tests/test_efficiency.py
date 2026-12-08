import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.efficiency import measure_inference, time_to_target


def test_time_to_target_uses_first_qualifying_epoch():
    rows = [
        {"epoch": "1", "training_seconds": "2.5", "validation_accuracy": "0.90"},
        {"epoch": "2", "training_seconds": "3.0", "validation_accuracy": "0.94"},
        {"epoch": "3", "training_seconds": "4.0", "validation_accuracy": "0.92"},
    ]
    assert time_to_target(rows, 0.94) == {
        "reached": True, "epoch": 2, "training_seconds": 5.5,
    }
    assert time_to_target(rows, 0.95) == {
        "reached": False, "epoch": None, "training_seconds": None,
    }
    with pytest.raises(ValueError):
        time_to_target([rows[1], rows[0]], 0.95)


def test_inference_times_complete_predict_calls():
    class CountingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def predict(self, images):
            self.calls += 1
            assert not torch.is_grad_enabled()
            return torch.zeros(len(images), dtype=torch.long)

    model = CountingModel()
    loader = DataLoader(TensorDataset(torch.randn(10, 4), torch.zeros(10)), batch_size=4)
    result = measure_inference(model, loader, torch.device("cpu"), warmup_batches=1, repeats=2)
    assert model.calls == 7  # one warmup, three batches in each repeat
    assert result["timed_batches"] == 6
    assert result["timed_images"] == 20
    assert result["throughput_images_per_second"] > 0

