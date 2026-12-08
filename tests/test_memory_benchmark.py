import os

import psutil

from experiments.benchmark_memory import summarize_memory
from src.evaluation.memory import process_peak_rss_mb


def test_process_peak_is_at_least_current_rss():
    current = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    assert process_peak_rss_mb() >= current - 1


def test_memory_summary_keeps_algorithms_separate():
    runs = [
        {"algorithm": "backprop", "seed": 42, "peak_process_rss_mb": 400.0,
         "peak_growth_during_training_mb": 20.0, "before_training": {"rss_mb": 370.0}},
        {"algorithm": "backprop", "seed": 123, "peak_process_rss_mb": 420.0,
         "peak_growth_during_training_mb": 22.0, "before_training": {"rss_mb": 380.0}},
        {"algorithm": "forward-forward", "seed": 42, "peak_process_rss_mb": 500.0,
         "peak_growth_during_training_mb": 30.0, "before_training": {"rss_mb": 470.0}},
    ]
    summary = summarize_memory(runs)
    assert summary["backprop"]["metrics"]["peak_process_rss_mb"]["mean"] == 410.0
    assert summary["forward-forward"]["metrics"]["peak_process_rss_mb"]["mean"] == 500.0
    assert summary["forward-forward"]["metrics"]["peak_process_rss_mb"]["std"] is None

