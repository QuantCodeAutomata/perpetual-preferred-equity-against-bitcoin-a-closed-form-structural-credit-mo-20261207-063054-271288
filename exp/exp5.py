"""Exp 5: price sensitivity to the discount rate r and the two opposing channels (Table 3)."""

import numpy as np

from exp.common import save_metrics, save_table
from src import config as C
from src import model, paper_tables as P, statics, tables as T


def main() -> None:
    labels = [str(r) for r in C.R_GRID]
    table = T.price_table(C.BCY_GRID, {l: {"r": r} for l, r in zip(labels, C.R_GRID)})
    cmp = T.compare_to_published(table, T.published_frame(P.TABLE_3, P.TABLE_3_COLUMNS, labels), 3)
    save_table(table, "exp5_table3_r")

    # dP/dr by central differences on a dense grid of r and BCY > 1
    r_dense = np.linspace(C.R_GRID[0], C.R_GRID[-1], 51)
    bcy_dense = np.linspace(1.5, 50.0, 98)
    dpdr = np.array([[statics.central_difference(lambda x, b=b: model.price(b, r=x), float(r), C.FD_STEP_R)
                      for r in r_dense] for b in bcy_dense])
    dpdr_table = np.array([[statics.central_difference(lambda x, b=b: model.price(b, r=x), r, C.FD_STEP_R)
                            for r in C.R_GRID] for b in C.BCY_GRID[1:]])

    lo, hi = table[labels[-1]], table[labels[0]]  # r = 8% and r = 3%
    rise = {b: float(100 * (hi.loc[b] / lo.loc[b] - 1)) for b in (2, 50)}
    dcb_by_r = {str(r): [model.dcb(b, t=C.T_BASE) for b in C.BCY_GRID] for r in C.R_GRID}
    asym = {str(r): C.C_BASE / r for r in C.R_GRID}
    betas = {str(r): model.beta(r, C.SIGMA_BASE) for r in C.R_GRID}
    metrics = {
        "cells_matched": int(cmp["match"].sum()), "cells_total": len(cmp),
        "bcy1_row_all_zero": bool((table.loc[1] == 0.0).all()),
        "dpdr_max_dense_grid": float(dpdr.max()), "dpdr_negative_on_dense_grid": bool((dpdr < 0).all()),
        "dpdr_max_on_table_grid": float(dpdr_table.max()),
        "dpdr_negative_on_table_grid": bool((dpdr_table < 0).all()),
        "rise_pct_bcy50_r8_to_r3": rise[50], "rise_pct_bcy2_r8_to_r3": rise[2],
        "price_bcy50_r3": float(hi.loc[50]), "price_bcy50_r8": float(lo.loc[50]),
        "price_bcy2_r3": float(hi.loc[2]), "price_bcy2_r8": float(lo.loc[2]),
        "dcb_invariant_to_r": len({tuple(v) for v in dcb_by_r.values()}) == 1,
        "asymptotes": asym, "betas": betas,
    }
    save_metrics(metrics, "exp5_metrics")
    print(table.round(3).to_string())
    print(metrics)
    assert metrics["cells_matched"] == metrics["cells_total"]


if __name__ == "__main__":
    main()
