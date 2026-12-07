"""First-passage closed forms and Monte Carlo (Appendix A): breach factor, finite-horizon law, 2*Phi(-DCB)."""

import math

import numpy as np
from scipy.stats import norm

from data.generate_synthetic import generate_hitting_times
from src import model


def finite_horizon_hit_prob(x0: float, log_drift: float, sigma: float, t: float) -> float:
    """Eq. (A.12): P(tau <= T) for X_t = x0 + nu t + sigma W_t hitting 0 from x0 > 0 (nu = log-drift)."""
    s = sigma * math.sqrt(t)
    return float(norm.cdf((-x0 - log_drift * t) / s)
                 + math.exp(-2.0 * log_drift * x0 / sigma ** 2) * norm.cdf((-x0 + log_drift * t) / s))


def mc_breach_factor_and_price(bcy: float, r: float, sigma: float, c: float, alpha: float, dt: float,
                               t_max: float, n_paths: int, rng: np.random.Generator,
                               bridge: bool) -> dict[str, float]:
    """Risk-neutral simulation of E[e^{-r tau} 1{tau<inf}] (A.11) and the present value (3.7).

    X_0 = ln(BCY), log-drift r - sigma^2/2. PV = (c/r)(1 - e^{-r tau}) + e^{-r tau} R with R = (1-alpha) c
    (V_B = c). Unbreached paths at t_max contribute PV = c/r and discount factor 0.
    Returns means and standard errors.
    """
    tau = generate_hitting_times(math.log(bcy), r - 0.5 * sigma ** 2, sigma, dt, t_max, n_paths, rng, bridge)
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
    tau = generate_hitting_times(x0, log_drift, sigma, dt, max(horizons), n_paths, rng, bridge)
    out = {}
    for t in horizons:
        p = float((tau <= t + 1e-12).mean())
        out[t] = (p, math.sqrt(max(p * (1 - p), 1e-12) / n_paths))
    return out
