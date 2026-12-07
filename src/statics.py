"""Comparative statics of price, running yield, yield spread and DCB (Sec. 4.7, Table 6)."""

from collections.abc import Callable

import numpy as np

from src import model

INPUTS = ["bcy", "sigma", "r", "alpha", "t"]  # Table 6 columns, in the paper's order
OUTPUTS = ["price", "yield", "spread", "dcb"]  # Table 6 rows


def outputs(bcy: float, sigma: float, r: float, alpha: float, t: float, c: float = 10.0) -> dict[str, float]:
    """P0 (eq. 3.7), running yield y = c/P0, spread y - r and DCB (eq. 3.9). Yield/spread need P0 > 0."""
    p = model.price(bcy, c=c, r=r, sigma=sigma, alpha=alpha)
    y = c / p if p > 0.0 else float("nan")
    return {"price": p, "yield": y, "spread": y - r, "dcb": model.dcb(bcy, sigma=sigma, t=t)}


def central_difference(f: Callable[[float], float], x: float, h: float) -> float:
    """Central finite difference (f(x+h) - f(x-h)) / (2h)."""
    return (f(x + h) - f(x - h)) / (2.0 * h)


def partial(output: str, wrt: str, point: dict[str, float], steps: dict[str, float]) -> float:
    """Partial derivative of one output with respect to one input at `point` by central differences."""
    if wrt not in INPUTS or output not in OUTPUTS:
        raise ValueError("unknown input or output")

    def f(x: float) -> float:
        return outputs(**{**point, wrt: x})[output]

    return central_difference(f, point[wrt], steps[wrt])


def sign_of(x: float, tol: float = 1e-9) -> str:
    """'+', '-' or '0' with an absolute tolerance for exact zeros."""
    return "0" if abs(x) <= tol else ("+" if x > 0 else "-")


def spread_r_derivative_grid(bcy_grid: np.ndarray, r_grid: np.ndarray, sigma: float, alpha: float,
                             step_r: float, c: float = 10.0) -> np.ndarray:
    """d(y - r)/dr on a (len(bcy_grid), len(r_grid)) grid by central differences (starred cell of Table 6)."""
    out = np.empty((len(bcy_grid), len(r_grid)))
    for i, b in enumerate(bcy_grid):
        for j, r in enumerate(r_grid):
            f = lambda x, b=b: outputs(b, sigma, x, alpha, 5.0, c)["spread"]
            out[i, j] = central_difference(f, float(r), step_r)
    return out
