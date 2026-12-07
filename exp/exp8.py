"""Exp 8: comparative statics of price, running yield, yield spread and DCB (Table 6)."""

import numpy as np
import pandas as pd

from exp.common import plt, save_figure, save_metrics, save_table
from src import config as C
from src import statics

EXPECTED = {  # Table 6, rows in order of statics.INPUTS: bcy, sigma, r, alpha, T
    "price": ["+", "-", "-", "-", "0"],
    "yield": ["-", "+", "+", "+", "0"],
    "spread": ["-", "+", "-", "+", "0"],
    "dcb": ["+", "-", "0", "0", "-"],
}
STEPS = {"bcy": C.FD_STEP_BCY, "sigma": C.FD_STEP_SIGMA, "r": C.FD_STEP_R, "alpha": C.FD_STEP_ALPHA, "t": 0.01}


def sign_table(point: dict[str, float]) -> pd.DataFrame:
    """Signs of all 4x5 partial derivatives at `point`."""
    return pd.DataFrame({out: [statics.sign_of(statics.partial(out, w, point, STEPS)) for w in statics.INPUTS]
                         for out in statics.OUTPUTS}, index=statics.INPUTS).T


def sweep_agreement() -> tuple[int, int, list[dict]]:
    """Check the Table 6 signs on a grid spanning the Sec. 4.1-4.4 sweeps; returns (agreeing, total, failures)."""
    agree = total = 0
    failures: list[dict] = []
    for bcy in C.BCY_GRID[1:]:
        for sigma in C.SIGMA_GRID:
            for r in C.R_GRID:
                for alpha in (0.0, 0.25, 0.5, 0.75, 0.9):  # alpha < 1 keeps a distinct interior step
                    for t in C.T_GRID:
                        point = {"bcy": float(bcy), "sigma": sigma, "r": r, "alpha": alpha, "t": t}
                        signs = sign_table(point)
                        for out in statics.OUTPUTS:
                            total += 1
                            if list(signs.loc[out]) == EXPECTED[out]:
                                agree += 1
                            else:
                                failures.append({**point, "output": out, "signs": "".join(signs.loc[out])})
    return agree, total, failures


def main() -> None:
    base = {"bcy": 10.0, "sigma": C.SIGMA_BASE, "r": C.R_BASE, "alpha": C.ALPHA_BASE, "t": C.T_BASE}
    base_signs = sign_table(base)
    save_table(base_signs, "exp8_table6_signs_base_case")
    agree, total, failures = sweep_agreement()
    save_table(pd.DataFrame(failures, columns=["bcy", "sigma", "r", "alpha", "t", "output", "signs"]),
               "exp8_sweep_sign_failures", index=False)

    bcy_grid = np.linspace(*C.STAR_BCY_RANGE, C.STAR_BCY_GRID_N)
    r_grid = np.linspace(*C.STAR_R_RANGE, C.STAR_R_GRID_N)
    star = statics.spread_r_derivative_grid(bcy_grid, r_grid, C.SIGMA_BASE, C.ALPHA_BASE, C.FD_STEP_R)
    i_min, j_min = np.unravel_index(star.argmin(), star.shape)
    i_max, j_max = np.unravel_index(star.argmax(), star.shape)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(star, origin="lower", aspect="auto", cmap="viridis",
                   extent=[r_grid[0], r_grid[-1], bcy_grid[0], bcy_grid[-1]])
    fig.colorbar(im, label="d(y - r)/dr")
    ax.set_xlabel("r")
    ax.set_ylabel("BCY0")
    ax.set_title("Starred cell of Table 6: d(spread)/dr")
    save_figure(fig, "exp8_star_cell_heatmap")

    t_inv = max(abs(statics.outputs(10.0, C.SIGMA_BASE, C.R_BASE, 1.0, t)[o] - statics.outputs(
        10.0, C.SIGMA_BASE, C.R_BASE, 1.0, 5.0)[o]) for t in C.T_GRID for o in ("price", "yield", "spread"))
    metrics = {
        "base_case_signs_match_table6": all(list(base_signs.loc[o]) == EXPECTED[o] for o in statics.OUTPUTS),
        "sweep_checks": total, "sweep_checks_agreeing": agree,
        "star_cell_max": float(star.max()), "star_cell_min": float(star.min()),
        "star_cell_all_negative": bool((star < 0).all()),
        "star_cell_min_at_bcy_r": [float(bcy_grid[i_min]), float(r_grid[j_min])],
        "star_cell_max_at_bcy_r": [float(bcy_grid[i_max]), float(r_grid[j_max])],
        "price_yield_spread_T_invariance_max_abs": float(t_inv),
        "dcb_r_alpha_invariant": base_signs.loc["dcb", "r"] == "0" and base_signs.loc["dcb", "alpha"] == "0",
    }
    save_metrics(metrics, "exp8_metrics")
    print(base_signs.to_string())
    print(metrics)


if __name__ == "__main__":
    main()
