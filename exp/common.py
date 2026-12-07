"""Shared helpers for experiment scripts: output paths and saving of aggregate tables, metrics and figures."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def save_table(frame: pd.DataFrame, name: str, index: bool = True) -> Path:
    """Write an aggregate table (rows are parameter settings, never dates) to results/<name>.csv."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    frame.to_csv(path, index=index, float_format="%.6f")
    return path


def save_metrics(metrics: dict, name: str) -> Path:
    """Write scalar metrics to results/<name>.json."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(metrics, indent=2, sort_keys=True, default=_plain))
    return path


def save_figure(fig: plt.Figure, name: str) -> Path:
    """Write a static figure to results/<name>.png and close it."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _plain(obj):
    """JSON fallback for numpy scalars."""
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"not serialisable: {type(obj)}")
