"""Exp 11: integrated worked example at base case, Table C.1 and Figure C.1."""

import numpy as np

from exp.common import plt, save_figure, save_metrics, save_table
from src import config as C
from src import model, paper_tables as P, tables as T


def main() -> None:
    c1 = T.table_c1(C.BCY_GRID_C1)
    dec = {"price": 3, "dcb_T5": 3, "p_T1": 4, "p_T5": 4, "p_T10": 4}
    cmp = T.compare_to_published(c1, T.published_frame(P.TABLE_C1, P.TABLE_C1_COLUMNS, P.TABLE_C1_COLUMNS), dec)
    save_table(c1, "exp11_table_c1")

    asym = C.C_BASE / C.R_BASE
    scaling_dev = 0.0
    for c in C.C_SCALING_CHECK:
        scaled = T.table_c1(C.BCY_GRID_C1, c=c)
        scaling_dev = max(scaling_dev,
                          float(np.abs(scaled["price"] - c1["price"] * c / C.C_BASE).max()),
                          float(np.abs(scaled.drop(columns="price") - c1.drop(columns="price")).max().max()))
    dcb_cols = {t: np.array([model.dcb(b, t=t) for b in C.BCY_GRID_C1[1:]]) for t in C.T_GRID_C1}
    scale_dev = max(float(np.abs(dcb_cols[t] * np.sqrt(t / C.T_GRID_C1[0]) - dcb_cols[C.T_GRID_C1[0]]).max())
                    for t in C.T_GRID_C1)
    prob_rises = bool(((c1["p_T1"] <= c1["p_T5"]) & (c1["p_T5"] <= c1["p_T10"])).all())

    horizons = np.linspace(0.05, 10.0, 400)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for b in (2, 5, 10, 20, 50):
        ax.plot(horizons, [model.breach_prob(b, t=t) for t in horizons], label=f"BCY0={b}")
    ax.set_yscale("log")
    ax.set_xlabel("Horizon T (years)")
    ax.set_ylabel("Drift-free breach probability 2*Phi(-DCB)")
    ax.set_title("Drift-free breach probability vs horizon (not a default-probability estimate)")
    ax.legend()
    save_figure(fig, "exp11_figC1_breach_probability")

    metrics = {
        "cells_matched": int(cmp["match"].sum()), "cells_total": len(cmp),
        "barrier_row": [float(v) for v in c1.loc[1]],
        "bcy50_share_of_asymptote": float(c1.loc[50, "price"] / asym),
        "bcy50_dcb_T5": float(c1.loc[50, "dcb_T5"]), "bcy50_prob_T10": float(c1.loc[50, "p_T10"]),
        "dividend_scaling_max_abs_deviation": scaling_dev,
        "dcb_sqrtT_scaling_max_abs_deviation": scale_dev,
        "probabilities_rise_with_T": prob_rises,
        "curves_tend_to_one": bool(all(model.breach_prob(b, t=1.0e6) > 0.99 for b in (2, 5, 10, 20, 50))),
    }
    save_metrics(metrics, "exp11_metrics")
    print(c1.round(4).to_string())
    print(metrics)
    assert metrics["cells_matched"] == metrics["cells_total"]


if __name__ == "__main__":
    main()
