"""Exp 4: price sensitivity to reserve volatility sigma and the asymptote-share analysis (Table 2, Figure 3)."""

import numpy as np

from exp.common import plt, save_figure, save_metrics, save_table
from src import config as C
from src import model, paper_tables as P, tables as T


def main() -> None:
    labels = [str(s) for s in C.SIGMA_GRID]
    table = T.price_table(C.BCY_GRID, {l: {"sigma": s} for l, s in zip(labels, C.SIGMA_GRID)})
    cmp = T.compare_to_published(table, T.published_frame(P.TABLE_2, P.TABLE_2_COLUMNS, labels), 3)
    asym = C.C_BASE / C.R_BASE
    shares = {s: float(table.loc[50, l] / asym) for l, s in zip(labels, C.SIGMA_GRID)}
    dcb = {s: np.array([model.dcb(b, sigma=s, t=C.T_BASE) for b in C.BCY_GRID[1:]]) for s in C.SIGMA_GRID}
    save_table(table, "exp4_table2_sigma")
    betas = {str(s): model.beta(C.R_BASE, s) for s in C.SIGMA_GRID}
    grid = np.linspace(1.0, 50.0, 491)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for s in C.SIGMA_GRID:
        ax.plot(grid, [model.price(b, sigma=s) for b in grid], lw=2 if s == 0.5 else 1,
                label=f"sigma={s:.0%}, beta={model.beta(C.R_BASE, s):.3f}")
    ax.axhline(100.0, color="red", ls=":", label="$100 face value")
    ax.set_xlabel("BCY0")
    ax.set_ylabel("Price per $100 face")
    ax.set_title("Price vs coverage for sigma = 40/50/60% (Figure 3 analog)")
    ax.legend()
    save_figure(fig, "exp4_fig3_price_vs_sigma")
    cols = labels
    metrics = {
        "cells_matched": int(cmp["match"].sum()), "cells_total": len(cmp), "betas": betas,
        "share_bcy50_sigma40": shares[0.40], "share_bcy50_sigma50": shares[0.50], "share_bcy50_sigma60": shares[0.60],
        "share_loss_40_to_60_pp": 100 * (shares[0.40] - shares[0.60]),
        "price_decreasing_in_sigma_all_bcy": bool(
            ((table[cols[0]] > table[cols[1]]) & (table[cols[1]] > table[cols[2]]))[1:].all()),
        "concave_all_sigma": all(bool(np.all(np.diff([model.price(b, sigma=s) for b in grid], 2) < 0)) for s in C.SIGMA_GRID),
        "dcb_ratio_40_over_50_max_dev": float(np.abs(dcb[0.40] / dcb[0.50] - 1.25).max()),
        "dcb_ratio_60_over_50_max_dev": float(np.abs(dcb[0.60] / dcb[0.50] - 50 / 60).max()),
    }
    save_metrics(metrics, "exp4_metrics")
    print(table.round(3).to_string())
    print(metrics)
    assert metrics["cells_matched"] == metrics["cells_total"]


if __name__ == "__main__":
    main()
