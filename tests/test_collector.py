"""Tests for the results collector module."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.collector import (
    collect_and_summarize_results,
    list_of_flat_dict_to_dict_of_list,
)


def test_list_of_flat_dict_to_dict_of_list():
    input_list = [
        {"a": 1, "b": 2},
        {"a": 3, "b": 4},
    ]
    result = list_of_flat_dict_to_dict_of_list(input_list)
    assert list(result["a"]) == [1, 3]
    assert list(result["b"]) == [2, 4]


def test_collect_and_summarize_results():
    stats = [
        {"Return": 1.0, "Horizon": 200, "Success_Rate": 1.0},
        {"Return": 0.5, "Horizon": 400, "Success_Rate": 0.0},
    ]
    summary = collect_and_summarize_results(stats)
    assert summary["Return"] == 0.75
    assert summary["Horizon"] == 300.0
    assert summary["Success_Rate"] == 0.5
    assert summary["Num_Success"] == 1.0


def test_collect_empty():
    summary = collect_and_summarize_results([])
    assert summary == {}
