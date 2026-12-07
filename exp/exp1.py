"""Exp 1: reference implementation and validation against the Appendix D.5 test vectors and Tables 1-5, C.1."""

import numpy as np
import pandas as pd

from exp.common import plt, save_figure, save_metrics, save_table
from src import config as C
from src import model, paper_tables as P, tables as T


def table_checks() -> pd.DataFrame:
    """Cell-by-cell comparison of every published table with the recomputed values at printed precision."""
    specs = {
        "Table 1": (P.TABLE_1, P.TABLE_1_COLUMNS, "alpha", T.price_table),
        "Table 2": (P.TABLE_2, P.TABLE_2_COLUMNS, "sigma", T.price_table),
        "Table 3": (P.TABLE_3, P.TABLE_3_COLUMNS, "r", T.price_table),
        "Table 4": (P.TABLE_4, P.TABLE_4_COLUMNS, "t", T.dcb_table),
    }
    parts = []
    for name, (pub, cols, kw, builder) in specs.items():
        labels = [str(x) for x in cols]
        comp = builder(list(pub), {l: {kw: x} for l, x in zip(labels, cols)})
        cmp = T.compare_to_published(comp, T.published_frame(pub, cols, labels), 3)
        cmp.insert(0, "table", name)
        parts.append(cmp)
    labels = [str(k) for k in P.TABLE_5_COLUMNS]
    comp = T.price_table(list(P.TABLE_5), {l: {"v_b": k * C.C_BASE} for l, k in zip(labels, P.TABLE_5_COLUMNS)})
    cmp = T.compare_to_published(comp, T.published_frame(P.TABLE_5, P.TABLE_5_COLUMNS, labels), 3)
    cmp.insert(0, "table", "Table 5")
    parts.append(cmp)
    c1 = T.table_c1(list(P.TABLE_C1))
    dec = {"price": 3, "dcb_T5": 3, "p_T1": 4, "p_T5": 4, "p_T10": 4}
    cmp = T.compare_to_published(c1, T.published_frame(P.TABLE_C1, P.TABLE_C1_COLUMNS, P.TABLE_C1_COLUMNS), dec)
    cmp.insert(0, "table", "Table C.1")
    parts.append(cmp)
    return pd.concat(parts, ignore_index=True)


def test_vector_table() -> pd.DataFrame:
    """The four Appendix D.5 vectors at full precision and rounded to printed precision."""
    rows = []
    for label, fn, kwargs, printed, dec in P.TEST_VECTORS:
        value = getattr(model, fn)(**kwargs)
        rows.append({"vector": label, "computed": value, "rounded": round(value, dec),
                     "printed": printed, "match": round(value, dec) == printed})
    return pd.DataFrame(rows)


def edge_conventions() -> dict[str, bool]:
    """Price at the barrier equals R; domain errors below the barrier."""
    def raises(f) -> bool:
        try:
            f()
        except ValueError:
            return True
        return False

    return {
        "price_at_barrier_equals_recovery_alpha1": model.price(1) == 0.0,
        "price_at_barrier_equals_recovery_alpha0": model.price(1, alpha=0.0) == 10.0,
        "price_at_barrier_equals_recovery_alpha_half": model.price(1, alpha=0.5) == 5.0,
        "price_below_barrier_raises": raises(lambda: model.price(0.9)),
        "dcb_below_barrier_raises": raises(lambda: model.dcb(0.9)),
        "price_kappa2_below_barrier_raises": raises(lambda: model.price(1.5, v_b=20.0)),
    }


def breach_factor_doubling() -> pd.DataFrame:
    """Ratio of the breach factor at 2*BCY to that at BCY; equals 2^-beta at the base case."""
    rows = [{"BCY0": b, "factor": model.breach_factor(b), "factor_2x": model.breach_factor(2 * b),
             "ratio": model.breach_factor(2 * b) / model.breach_factor(b)} for b in C.DOUBLING_BCY]
    return pd.DataFrame(rows)


def plot_price_curve() -> None:
    """Figure 1 analog: base-case price vs BCY with the perpetuity asymptote and $100 face line."""
    grid = np.linspace(1.0, C.BCY_PLOT_MAX, C.BCY_PLOT_POINTS)
    prices = [model.price(b) for b in grid]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(grid, prices, label="closed-form price, eq. (3.8)")
    ax.axhline(C.C_BASE / C.R_BASE, color="gray", ls="--", label=f"asymptote c/r = ${C.C_BASE / C.R_BASE:.2f}")
    ax.axhline(100.0, color="red", ls=":", label="$100 face value")
    ax.set_xlabel("Bitcoin Coverage Years (BCY)")
    ax.set_ylabel("Price per $100 face")
    ax.set_title("Base-case price vs coverage (alpha=1, r=4.4%, sigma=50%)")
    ax.legend()
    save_figure(fig, "exp1_fig1_price_curve")


def main() -> None:
    vectors = test_vector_table()
    checks = table_checks()
    edges = edge_conventions()
    doubling = breach_factor_doubling()
    grid = np.linspace(1.0, C.BCY_PLOT_MAX, C.BCY_PLOT_POINTS)
    prices = np.array([model.price(b) for b in grid])
    summary = checks.groupby("table").agg(cells=("match", "size"), matched=("match", "sum"))
    save_table(vectors, "exp1_test_vectors", index=False)
    save_table(summary, "exp1_table_match_summary")
    save_table(doubling, "exp1_breach_factor_doubling", index=False)
    plot_price_curve()
    metrics = {
        "test_vectors_matched": int(vectors["match"].sum()), "test_vectors_total": len(vectors),
        "table_cells_matched": int(checks["match"].sum()), "table_cells_total": len(checks),
        "edge_conventions": edges,
        "price_curve_increasing": bool(np.all(np.diff(prices) > 0)),
        "price_curve_concave": bool(np.all(np.diff(prices, 2) < 0)),
        "price_bcy10": model.price(10), "price_bcy50": model.price(50),
        "asymptote": C.C_BASE / C.R_BASE,
        "breach_factor_ratio_mean": float(doubling["ratio"].mean()),
        "breach_factor_ratio_expected": 2.0 ** -model.beta(),
    }
    save_metrics(metrics, "exp1_metrics")
    print(vectors.to_string(index=False))
    print(summary.to_string())
    print(metrics)
    assert metrics["table_cells_matched"] == metrics["table_cells_total"]


if __name__ == "__main__":
    main()
