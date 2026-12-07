"""Integration tests: closed-form experiment scripts run end to end and report full agreement with the paper's tables."""

import importlib
import json

import pytest

from exp import common


@pytest.fixture()
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RESULTS_DIR", tmp_path)
    return tmp_path


@pytest.mark.parametrize("name", ["exp1", "exp3", "exp4", "exp5", "exp6", "exp7", "exp11"])
def test_table_experiments_match_all_published_cells(name, results_dir):
    importlib.import_module(f"exp.{name}").main()
    metrics = json.loads((results_dir / f"{name}_metrics.json").read_text())
    matched = metrics.get("cells_matched", metrics.get("table_cells_matched"))
    total = metrics.get("cells_total", metrics.get("table_cells_total"))
    assert matched == total and total > 0


def test_comparative_statics_signs_and_star_cell(results_dir):
    importlib.import_module("exp.exp8").main()
    metrics = json.loads((results_dir / "exp8_metrics.json").read_text())
    assert metrics["base_case_signs_match_table6"]
    assert metrics["star_cell_all_negative"]
    assert metrics["sweep_checks_agreeing"] == metrics["sweep_checks"]
