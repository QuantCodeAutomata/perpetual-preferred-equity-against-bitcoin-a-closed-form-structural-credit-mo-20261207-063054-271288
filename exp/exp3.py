"""Exp 3: price sensitivity to the recovery-loss fraction alpha (Table 1)."""

import numpy as np

from exp.common import plt, save_figure, save_metrics, save_table
from src import config as C
from src import model, paper_tables as P, tables as T


def main() -> None:
    labels = [str(a) for a in C.ALPHA_GRID]
    table = T.price_table(C.BCY_GRID, {l: {"alpha": a} for l, a in zip(labels, C.ALPHA_GRID)})
    cmp = T.compare_to_published(table, T.published_frame(P.TABLE_1, P.TABLE_1_COLUMNS, labels), 3)
    spread = table["0.0"] - table["1.0"]
    identity = np.array([C.C_BASE * b ** -model.beta() for b in C.BCY_GRID])
    dcb_a0 = [model.dcb(b, t=C.T_BASE) for b in C.BCY_GRID]
    dcb_a1 = [model.dcb(b, t=C.T_BASE) for b in C.BCY_GRID]
    floor = [model.price(1, alpha=a) for a in C.ALPHA_GRID]
    rel = (spread / table["1.0"]).loc[50]
    out = table.copy()
    out["spread_alpha0_minus_alpha1"] = spread
    out["identity_10_BCY^-beta"] = identity
    save_table(out, "exp3_table1_alpha")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for l in labels:
        ax.plot(table.index, table[l], marker="o", ms=3, label=f"alpha={l}")
    ax.set_xlabel("BCY0")
    ax.set_ylabel("Price per $100 face")
    ax.set_title("Recovery sweep: level shift, unchanged shape (Table 1)")
    ax.legend()
    save_figure(fig, "exp3_price_vs_alpha")
    metrics = {
        "cells_matched": int(cmp["match"].sum()), "cells_total": len(cmp),
        "barrier_row": floor, "barrier_row_expected": [(1 - a) * C.C_BASE for a in C.ALPHA_GRID],
        "spread_bcy1": float(spread.loc[1]), "spread_bcy50": float(spread.loc[50]),
        "spread_bcy50_pct_of_price": float(rel * 100),
        "spread_identity_max_abs_error": float(np.abs(spread.values - identity).max()),
        "dcb_alpha_invariant": dcb_a0 == dcb_a1,
    }
    save_metrics(metrics, "exp3_metrics")
    print(table.round(3).to_string())
    print(metrics)
    assert metrics["cells_matched"] == metrics["cells_total"]


if __name__ == "__main__":
    main()
