"""Synthetic reserve paths: geometric Brownian motion first-passage times (App. A, Section 5)."""

import math

import numpy as np


def generate_hitting_times(x0: float, log_drift: float, sigma: float, dt: float, horizon: float,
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


def generate_barrier_hit_times(barriers: np.ndarray, v0: float, nu: float, sigma: float, dt: float,
                           horizon: float, n_paths: int, rng: np.random.Generator,
                           chunk: int = 20_000) -> np.ndarray:
    """First grid time at which V <= each barrier, GBM with drift nu; shape (n_paths, n_barriers).

    Exact log-Euler steps; np.inf when the barrier is not hit before `horizon`.
    """
    n_steps = int(round(horizon / dt))
    out = np.full((n_paths, len(barriers)), np.inf)
    logb = np.log(np.asarray(barriers, dtype=float))
    for start in range(0, n_paths, chunk):
        m = min(chunk, n_paths - start)
        logv = np.full(m, np.log(v0))
        res = np.full((m, len(barriers)), np.inf)
        for k in range(1, n_steps + 1):
            logv += (nu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(m)
            hit = (logv[:, None] <= logb[None, :]) & np.isinf(res)
            res[hit] = k * dt
            if np.all(np.isfinite(res[:, -1])) and np.all(np.isfinite(res)):
                break
        out[start:start + m] = res
    return out
