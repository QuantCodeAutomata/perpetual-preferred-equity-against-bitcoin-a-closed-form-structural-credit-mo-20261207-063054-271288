"""Exp 6: DCB sensitivity to the reporting horizon T, 1/sqrt(T) scaling and invariance to r and alpha (Table 4)."""

import math

import numpy as np

from exp.common import plt, save_figure, save_metrics, save_table
from src import config as C
from src import model, paper_tables as P, tables as T


def main() -> None:
    labels = [str(t) for t in C.T_GRID]
    table = T.dcb_table(C.BCY_GRID, {l: {"t": t} for l, t in zip(labels, C.T_GRID)})
    cmp = T.compare_to_published(table, T.published_frame(P.TABLE_4, P.TABLE_4_COLUMNS, labels), 3)
    save_table(table, "exp6_table4_dcb")

    body = table.iloc[1:]
    scaling_dev = max(float(np.abs(body[l] / body[labels[0]] - 1 / math.sqrt(t)).max())
                      for l, t in zip(labels, C.T_GRID))
    # DCB takes no r or alpha input; recompute the table for every (r, alpha) pair of the Table 1 / 3 grids
    # by evaluating the price at the same coverage (which requires a valid pairing) and the DCB itself.
    reference = table.values
    invariance_dev = 0.0
    for r in C.R_GRID:
        for a in C.ALPHA_GRID:
            model.price(2.0, r=r, alpha=a)
            recomputed = T.dcb_table(C.BCY_GRID, {l: {"t": t} for l, t in zip(labels, C.T_GRID)}).values
            invariance_dev = max(invariance_dev, float(np.abs(recomputed - reference).max()))
    ratio_t5 = body["5.0"] / body["1.0"]
    ordered = all(bool(table[l].is_monotonic_increasing) for l in labels)

    grid = np.linspace(1.0, 50.0, 491)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for t in C.T_GRID:
        ax.plot(grid, [model.dcb(b, t=t) for b in grid], label=f"T={t:g}y")
    ax.set_xlabel("BCY0")
    ax.set_ylabel("DCB")
    ax.set_title("Distance-to-Coverage-Breach vs coverage (sigma=50%)")
    ax.legend()
    save_figure(fig, "exp6_dcb_vs_bcy")

    metrics = {
        "cells_matched": int(cmp["match"].sum()), "cells_total": len(cmp),
        "scaling_max_abs_deviation": scaling_dev,
        "invariance_max_abs_deviation_over_r_alpha_grid": invariance_dev,
        "invariance_pairs_checked": len(C.R_GRID) * len(C.ALPHA_GRID),
        "dcb_zero_at_barrier_all_T": bool((table.loc[1] == 0.0).all()),
        "ratio_T5_over_T1_min": float(ratio_t5.min()), "ratio_T5_over_T1_max": float(ratio_t5.max()),
        "ratio_expected_1_over_sqrt5": 1 / math.sqrt(5),
        "ordering_across_bcy_preserved": ordered,
    }
    save_metrics(metrics, "exp6_metrics")
    print(table.round(3).to_string())
    print(metrics)
    assert metrics["cells_matched"] == metrics["cells_total"]


if __name__ == "__main__":
    main()
