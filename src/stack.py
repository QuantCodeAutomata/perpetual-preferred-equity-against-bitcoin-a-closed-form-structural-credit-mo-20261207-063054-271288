"""Multi-tranche preferred stack priced through cumulative dividend barriers (Sec. 5, zero recovery)."""

import numpy as np

from src import model


def stack_quantities(dividends: list[float], coverage: float, r: float = 0.044, sigma: float = 0.50,
                     kappa: float = 1.0, t: float = 5.0) -> dict[str, np.ndarray]:
    """Per-tranche quantities for a stack ordered senior (index 0) to junior (index n-1).

    dividends: dollar dividends c_i per $100 face (Sec. 5.2); coverage: whole-stack V0/C with C = sum c_i.
    Returns arrays keyed D, K, bcy, q, price, dcb, plus scalars-in-array 'composite' (P_comp, length 1).
    D_i = sum_{j<=i} c_j; K_i = kappa*D_i; BCY_i = V0/K_i; q_i = BCY_i^-beta; P_i = (c_i/r)(1-q_i).
    """
    c = np.asarray(dividends, dtype=float)
    if c.ndim != 1 or c.size == 0 or np.any(c <= 0.0):
        raise ValueError("dividends must be a non-empty vector of positive values")
    total = c.sum()
    v0 = coverage * total
    D = np.cumsum(c)
    K = kappa * D
    if v0 < K[-1]:
        raise ValueError("reserve below the most junior barrier")
    bcy = v0 / K
    b = model.beta(r, sigma)
    q = bcy ** (-b)
    price = (c / r) * (1.0 - q)
    dcb = np.log(bcy) / (sigma * np.sqrt(t))
    composite = (total / r) * (1.0 - q[-1])
    return {"D": D, "K": K, "bcy": bcy, "q": q, "price": price, "dcb": dcb,
            "composite": np.array([composite]), "c": c}


def seniority_value(dividends: list[float], coverage: float, r: float = 0.044, sigma: float = 0.50,
                    kappa: float = 1.0) -> tuple[float, float]:
    """Proposition 2: (sum P_i - P_comp, closed form (1/r) sum c_i (q_n - q_i))."""
    s = stack_quantities(dividends, coverage, r, sigma, kappa)
    lhs = s["price"].sum() - s["composite"][0]
    rhs = float(np.sum(s["c"] * (s["q"][-1] - s["q"])) / r)
    return float(lhs), rhs


def dq_dsigma(bcy: np.ndarray, r: float, sigma: float) -> np.ndarray:
    """Analytic dq/dsigma = q ln(BCY) 4r/sigma^3 (volatility corollary, Sec. 5.3)."""
    q = bcy ** (-model.beta(r, sigma))
    return q * np.log(bcy) * 4.0 * r / sigma ** 3


def vega_magnitude(c_i: float, length: np.ndarray, r: float, sigma: float) -> np.ndarray:
    """c_i L e^{-beta L} (vega magnitude up to the common factor 4/sigma^3), L = ln BCY_i."""
    return c_i * length * np.exp(-model.beta(r, sigma) * length)
