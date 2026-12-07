"""Exp 2: ODE solution, boundary conditions, boundary cases and eventual-breach threshold (App. B, Sec. 4.6)."""

import math

import numpy as np
import pandas as pd

from data.generate_synthetic import generate_hitting_times
from exp.common import save_metrics, save_table
from src import config as C
from src import first_passage as fp
from src import model, ode_checks as oc


def deep_coverage() -> pd.DataFrame:
    """Price and share of c/r at very large coverage."""
    rows = [{"BCY0": b, "price": model.price(b), "share_of_asymptote": oc.asymptote_share(b)} for b in C.BCY_DEEP]
    return pd.DataFrame(rows)


def barrier_row() -> pd.DataFrame:
    """P(BCY=1, alpha) for the alpha grid at several (sigma, r): equals (1-alpha)*10 independently of both."""
    rows = []
    for a in C.ALPHA_GRID:
        for sigma, r in [(0.5, 0.044), (0.3, 0.08), (0.9, 0.01)]:
            rows.append({"alpha": a, "sigma": sigma, "r": r, "price": model.price(1, alpha=a, sigma=sigma, r=r),
                         "recovery": (1 - a) * C.C_BASE})
    return pd.DataFrame(rows)


def vol_limits() -> pd.DataFrame:
    """Price at BCY=50 for low and high volatility: approach to c/r and to R=0."""
    rows = []
    for s in C.SIGMA_LOW_VOL + C.SIGMA_HIGH_VOL:
        p = model.price(50, sigma=s)
        rows.append({"sigma": s, "price": p, "share_of_asymptote": p / (C.C_BASE / C.R_BASE),
                     "regime": "low" if s in C.SIGMA_LOW_VOL else "high"})
    return pd.DataFrame(rows).sort_values("sigma").reset_index(drop=True)


def eventual_breach() -> pd.DataFrame:
    """Simulated vs analytic probability of ever breaching, around sigma* = sqrt(2r)."""
    rng = np.random.default_rng(C.EB_SEED)
    x0 = math.log(C.EB_BCY0)
    rows = []
    for s in C.EB_SIGMAS:
        drift = C.R_BASE - 0.5 * s ** 2
        tau = generate_hitting_times(x0, drift, s, C.EB_DT, C.EB_T_MAX, C.EB_N_PATHS, rng, bridge=True)
        p = float((tau <= C.EB_T_MAX).mean())
        rows.append({"sigma": s, "above_threshold": s ** 2 > 2 * C.R_BASE, "mc_prob_by_Tmax": p,
                     "mc_se": math.sqrt(p * (1 - p) / C.EB_N_PATHS),
                     "closed_form_by_Tmax": fp.finite_horizon_hit_prob(x0, drift, s, C.EB_T_MAX),
                     "eventual_closed_form": oc.eventual_breach_prob(C.EB_BCY0, C.R_BASE, s)})
    return pd.DataFrame(rows)


def main() -> None:
    residual = oc.ode_residual()
    bcs = oc.boundary_conditions()
    deep, barrier, vols, eb = deep_coverage(), barrier_row(), vol_limits(), eventual_breach()
    save_table(deep, "exp2_deep_coverage", index=False)
    save_table(barrier, "exp2_barrier_row", index=False)
    save_table(vols, "exp2_vol_limits", index=False)
    save_table(eb, "exp2_eventual_breach", index=False)
    low = vols[vols.regime == "low"].set_index("sigma")["price"]
    high = vols[vols.regime == "high"].set_index("sigma")["price"]
    metrics = {
        "ode_residual": str(residual), "ode_residual_is_zero": residual == 0,
        "F_at_barrier": str(bcs["F_at_barrier"]), "F_limit_infinity": str(bcs["limit_at_infinity"]),
        "deep_share_bcy50": float(deep["share_of_asymptote"].iloc[0]),
        "deep_share_bcy1e6": float(deep["share_of_asymptote"].iloc[-1]),
        "deep_monotone": bool(deep["price"].is_monotonic_increasing),
        "barrier_row_max_abs_error": float((barrier["price"] - barrier["recovery"]).abs().max()),
        "low_vol_share_sigma40": float(low[0.40] / (C.C_BASE / C.R_BASE)),
        "low_vol_price_sigma0.001": float(low[0.001]),
        "low_vol_monotone": bool(low.sort_index(ascending=False).is_monotonic_increasing),
        "high_vol_share_sigma60": float(high[0.60] / (C.C_BASE / C.R_BASE)),
        "high_vol_price_sigma10": float(high[10.0]),
        "high_vol_monotone": bool(high.sort_index().is_monotonic_decreasing),
        "sigma_star": oc.sigma_star(C.R_BASE),
        "eventual_breach_one_above_threshold": bool(
            (eb[eb.above_threshold]["eventual_closed_form"] == 1.0).all()),
        "eventual_breach_max_z": float(((eb["mc_prob_by_Tmax"] - eb["closed_form_by_Tmax"]).abs() / eb["mc_se"]).max()),
    }
    save_metrics(metrics, "exp2_metrics")
    for t in (deep, barrier, vols, eb):
        print(t.to_string(index=False))
    print(metrics)


if __name__ == "__main__":
    main()
