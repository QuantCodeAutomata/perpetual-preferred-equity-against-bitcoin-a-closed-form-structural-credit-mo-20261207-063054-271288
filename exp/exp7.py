"""Exp 7: price sensitivity to the coverage-barrier convention kappa and the rescaling identity (Table 5)."""

import math

import numpy as np

from exp.common import save_metrics, save_table
from src import config as C
from src import model, paper_tables as P, tables as T


def dcb_kappa(bcy: float, kappa: float, sigma: float = C.SIGMA_BASE, t: float = C.T_BASE) -> float:
    """DCB at convention kappa: ln(BCY0/kappa)/(sigma sqrt(T)), via the shared dcb at coverage BCY0/kappa."""
    return model.dcb(bcy / kappa, sigma=sigma, t=t)


def main() -> None:
    labels = [str(k) for k in C.KAPPA_GRID]
    rows = list(P.TABLE_5)
    table = T.price_table(rows, {l: {"v_b": k * C.C_BASE} for l, k in zip(labels, C.KAPPA_GRID)})
    cmp = T.compare_to_published(table, T.published_frame(P.TABLE_5, P.TABLE_5_COLUMNS, labels), 3)
    save_table(table, "exp7_table5_kappa")

    dense = np.arange(C.BCY_DENSE_START, C.BCY_DENSE_STOP + 1e-9, C.BCY_DENSE_STEP)
    identity_dev = 0.0
    for k in C.KAPPA_IDENTITY_GRID:
        for b in dense[dense >= k]:
            direct = model.price(b, v_b=k * C.C_BASE)
            rescaled = model.price(b / k) if b / k >= 1.0 else 0.0
            identity_dev = max(identity_dev, abs(direct - rescaled))
    shift_dev = max(abs(model.price(b, v_b=0.5 * C.C_BASE) - model.price(2 * b)) for b in dense)
    barrier_degenerate = [model.price(k, v_b=k * C.C_BASE) for k in C.KAPPA_IDENTITY_GRID]
    dcb_zero = [dcb_kappa(k, k) for k in C.KAPPA_IDENTITY_GRID]
    dcb_check = abs(dcb_kappa(10.0, 2.0) - math.log(5.0) / (C.SIGMA_BASE * math.sqrt(C.T_BASE)))
    metrics = {
        "cells_matched": int(cmp["match"].sum()), "cells_total": len(cmp),
        "identity_max_abs_deviation": identity_dev, "identity_grid_points": len(dense),
        "kappas_checked": C.KAPPA_IDENTITY_GRID,
        "column_shift_max_abs_deviation": float(shift_dev),
        "price_at_barrier_each_kappa": barrier_degenerate,
        "kappa2_bcy2_price": model.price(2, v_b=20.0),
        "kappa2_bcy5_price": model.price(5, v_b=20.0), "test_vector_price_5_vb20": 62.657,
        "dcb_at_adjusted_barrier": dcb_zero, "dcb_kappa_formula_abs_error": dcb_check,
    }
    save_metrics(metrics, "exp7_metrics")
    print(table.round(3).to_string())
    print(metrics)
    assert metrics["cells_matched"] == metrics["cells_total"]


if __name__ == "__main__":
    main()
