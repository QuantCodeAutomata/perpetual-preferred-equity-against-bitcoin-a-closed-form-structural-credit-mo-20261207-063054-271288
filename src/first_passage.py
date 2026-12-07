"""First-passage closed forms and Monte Carlo (Appendix A): breach factor, finite-horizon law, 2*Phi(-DCB)."""

import math

import numpy as np
from scipy.stats import norm

from src import model


def finite_horizon_hit_prob(x0: float, log_drift: float, sigma: float, t: float) -> float:
    """Eq. (A.12): P(tau <= T) for X_t = x0 + nu t + sigma W_t hitting 0 from x0 > 0 (nu = log-drift)."""
    s = sigma * math.sqrt(t)
    return float(norm.cdf((-x0 - log_drift * t) / s)
                 + math.exp(-2.0 * log_drift * x0 / sigma ** 2) * norm.cdf((-x0 + log_drift * t) / s))


def simulate_hitting_times(x0: float, log_drift: float, sigma: float, dt: float, horizon: float,
                           n_paths: int, rng: np.random.Generator, bridge: bool = False,
                           chunk: int = 50_000) -> np.ndarray:
    """First-passage times of X_t = x0 + log_drift*t + sigma*W_t to 0 on a grid of step dt.

    Exact Gaussian increments. With bridge=True a step X_k, X_{k+1} > 0 also counts as a crossing with
    probability exp(-2 X_k X_{k+1} / (sigma^2 dt)) (Brownian-bridge correction for continuous monitoring).
    The crossing time is recorded at the end of the step. np.inf for paths not hit before `horizon`.
    Only paths still alive are advanced, which keeps long horizons cheap.
    """
    if x0 <= 0.0:
        raise ValueError("x0 must be positive")
    n_steps = int(round(horizon / dt))
    tau = np.full(n_paths, np.inf)
    sd = sigma * math.sqrt(dt)
    for start in range(0, n_paths, chunk):
        m = min(chunk, n_paths - start)
        idx = np.arange(start, start + m)
        x = np.full(m, x0)
        for k in range(1, n_steps + 1):
            x_new = x + log_drift * dt + sd * rng.standard_normal(x.size)
            hit = x_new <= 0.0
            if bridge:
                p = np.exp(-2.0 * x * np.maximum(x_new, 0.0) / (sigma ** 2 * dt))
                hit |= (~hit) & (rng.random(x.size) < p)
            tau[idx[hit]] = k * dt
            keep = ~hit
            idx, x = idx[keep], x_new[keep]
            if idx.size == 0:
                break
    return tau


def mc_breach_factor_and_price(bcy: float, r: float, sigma: float, c: float, alpha: float, dt: float,
                               t_max: float, n_paths: int, rng: np.random.Generator,
                               bridge: bool) -> dict[str, float]:
    """Risk-neutral simulation of E[e^{-r tau} 1{tau<inf}] (A.11) and the present value (3.7).

    X_0 = ln(BCY), log-drift r - sigma^2/2. PV = (c/r)(1 - e^{-r tau}) + e^{-r tau} R with R = (1-alpha) c
    (V_B = c). Unbreached paths at t_max contribute PV = c/r and discount factor 0.
    Returns means and standard errors.
    """
    tau = simulate_hitting_times(math.log(bcy), r - 0.5 * sigma ** 2, sigma, dt, t_max, n_paths, rng, bridge)
    disc = np.exp(-r * tau)  # exp(-inf) = 0 for unbreached paths
    recovery = (1.0 - alpha) * c
    pv = (c / r) * (1.0 - disc) + disc * recovery
    n = n_paths
    return {"breach_factor": float(disc.mean()), "breach_factor_se": float(disc.std(ddof=1) / math.sqrt(n)),
            "price": float(pv.mean()), "price_se": float(pv.std(ddof=1) / math.sqrt(n)),
            "frac_unbreached": float(np.isinf(tau).mean()),
            "closed_form_breach_factor": model.breach_factor(bcy, r, sigma),
            "closed_form_price": model.price(bcy, c=c, r=r, sigma=sigma, alpha=alpha)}


def mc_hit_prob(x0: float, log_drift: float, sigma: float, horizons: list[float], dt: float,
                n_paths: int, rng: np.random.Generator, bridge: bool) -> dict[float, tuple[float, float]]:
    """Estimated P(tau <= T) and its standard error for every horizon in one simulation."""
    tau = simulate_hitting_times(x0, log_drift, sigma, dt, max(horizons), n_paths, rng, bridge)
    out = {}
    for t in horizons:
        p = float((tau <= t + 1e-12).mean())
        out[t] = (p, math.sqrt(max(p * (1 - p), 1e-12) / n_paths))
    return out
