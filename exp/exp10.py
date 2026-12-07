"""Exp 10: Monte Carlo verification of the first-passage machinery (Appendix A)."""

import math
import resource

import numpy as np
import pandas as pd

from exp.common import plt, save_figure, save_metrics, save_table
from src import config as C
from src import first_passage as fp
from src import model


def breach_factor_and_price(rng: np.random.Generator) -> pd.DataFrame:
    """Risk-neutral breach factor (A.11) and present value (3.7) at alpha = 1 and alpha = 0."""
    rows = []
    for bcy in C.MC_BCY_GRID:
        for alpha in (1.0, 0.0):
            res = fp.mc_breach_factor_and_price(bcy, C.R_BASE, C.SIGMA_BASE, C.C_BASE, alpha, C.MC_DT_PERPETUAL,
                                                C.MC_T_MAX, C.MC_N_PATHS_PERPETUAL, rng, bridge=True)
            rows.append({"BCY0": bcy, "alpha": alpha, **res,
                         "z_breach_factor": (res["breach_factor"] - res["closed_form_breach_factor"])
                         / res["breach_factor_se"],
                         "z_price": (res["price"] - res["closed_form_price"]) / res["price_se"]})
    return pd.DataFrame(rows)


def _z(p: float, exact: float, se: float, n_paths: int) -> float:
    """Standardised error; the standard error is floored at the binomial value at the closed form so rare-event cells with no simulated hit stay finite."""
    return (p - exact) / max(se, math.sqrt(exact * (1.0 - exact) / n_paths))


def first_passage_distribution(rng: np.random.Generator) -> pd.DataFrame:
    """Finite-horizon first passage under physical drifts (A.12) and the drift-suppressed law (A.14)."""
    rows = []
    for mu in C.MC_MU_GRID + [None]:  # None: zero log-drift, the drift-suppressed convention
        log_drift = 0.0 if mu is None else mu - 0.5 * C.SIGMA_BASE ** 2
        for bcy in C.MC_BCY_GRID:
            x0 = math.log(bcy)
            sim = fp.mc_hit_prob(x0, log_drift, C.SIGMA_BASE, C.MC_T_GRID, C.MC_DT_FINITE,
                                 C.MC_N_PATHS_FINITE, rng, bridge=True)
            for t, (p, se) in sim.items():
                exact = (model.breach_prob(bcy, C.SIGMA_BASE, t) if mu is None
                         else fp.finite_horizon_hit_prob(x0, log_drift, C.SIGMA_BASE, t))
                rows.append({"setting": "drift-suppressed" if mu is None else f"mu={mu}", "BCY0": bcy, "T": t,
                             "simulated": p, "se": se, "closed_form": exact, "z": _z(p, exact, se, C.MC_N_PATHS_FINITE)})
    return pd.DataFrame(rows)


def discretisation_bias(rng: np.random.Generator) -> pd.DataFrame:
    """Zero-drift first-passage probability with and without the Brownian-bridge correction at three steps."""
    rows = []
    for bcy in (2, 5):
        x0 = math.log(bcy)
        for dt in C.MC_DT_BIAS:
            for bridge in (False, True):
                sim = fp.mc_hit_prob(x0, 0.0, C.SIGMA_BASE, [1.0, 5.0], dt, C.MC_N_PATHS_BIAS, rng, bridge)
                for t, (p, se) in sim.items():
                    exact = model.breach_prob(bcy, C.SIGMA_BASE, t)
                    rows.append({"BCY0": bcy, "T": t, "dt": dt, "bridge": bridge, "simulated": p, "se": se,
                                 "closed_form": exact, "bias": p - exact, "z": _z(p, exact, se, C.MC_N_PATHS_BIAS)})
    return pd.DataFrame(rows)


def plot_bias(bias: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sub = bias[(bias["BCY0"] == 2) & (bias["T"] == 5.0)]
    for bridge, grp in sub.groupby("bridge"):
        ax.errorbar(grp["dt"], grp["bias"], yerr=2 * grp["se"], marker="o", capsize=3,
                    label="Brownian-bridge corrected" if bridge else "discrete monitoring")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("time step (years)")
    ax.set_ylabel("simulated - closed form, Pr(tau <= 5y)")
    ax.set_title("Discretisation bias at BCY0 = 2, drift-free")
    ax.legend()
    save_figure(fig, "exp10_discretisation_bias")


def main() -> None:
    rng = np.random.default_rng(C.MC_SEED)
    bf = breach_factor_and_price(rng)
    save_table(bf, "exp10_breach_factor_price", index=False)
    dist = first_passage_distribution(rng)
    save_table(dist, "exp10_first_passage_distribution", index=False)
    bias = discretisation_bias(rng)
    save_table(bias, "exp10_discretisation_bias", index=False)
    plot_bias(bias)

    def summary(frame: pd.DataFrame, col: str = "z") -> dict[str, float]:
        z = frame[col].abs()
        return {"n": len(z), "max_abs_z": float(z.max()), "share_within_2se": float((z <= C.MC_Z_BAND).mean()),
                "share_within_3se": float((z <= 3.0).mean())}

    metrics = {
        "breach_factor": summary(bf, "z_breach_factor"),
        "price_alpha1": summary(bf[bf.alpha == 1.0], "z_price"),
        "price_alpha0": summary(bf[bf.alpha == 0.0], "z_price"),
        "max_frac_unbreached": float(bf["frac_unbreached"].max()),
        "physical_drift": summary(dist[dist.setting != "drift-suppressed"]),
        "drift_suppressed": summary(dist[dist.setting == "drift-suppressed"]),
        "bias_discrete": summary(bias[~bias.bridge]), "bias_bridge": summary(bias[bias.bridge]),
        "bias_discrete_mean_by_dt": {str(k): float(v) for k, v in bias[~bias.bridge].groupby("dt")["bias"].mean().items()},
        "bias_bridge_mean_by_dt": {str(k): float(v) for k, v in bias[bias.bridge].groupby("dt")["bias"].mean().items()},
        "peak_memory_MiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    save_metrics(metrics, "exp10_metrics")
    print(bf.round(4).to_string(index=False))
    print(dist.round(4).to_string(index=False))
    print(bias.round(4).to_string(index=False))
    print(metrics)


if __name__ == "__main__":
    main()
