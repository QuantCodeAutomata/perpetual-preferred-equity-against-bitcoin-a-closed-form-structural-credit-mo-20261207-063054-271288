"""Table builders and comparison against published values. All cells call src.model (one implementation)."""

from collections.abc import Callable, Sequence

import pandas as pd

from src import model


def build_table(bcy_grid: Sequence[float], columns: dict[str, dict],
                fn: Callable[..., float]) -> pd.DataFrame:
    """Evaluate fn(bcy=..., **kwargs) for every BCY (rows) and column spec (labelled columns)."""
    if not columns:
        raise ValueError("columns must not be empty")
    data = {label: [fn(bcy=b, **kw) for b in bcy_grid] for label, kw in columns.items()}
    return pd.DataFrame(data, index=pd.Index(list(bcy_grid), name="BCY0"))


def price_table(bcy_grid: Sequence[float], columns: dict[str, dict]) -> pd.DataFrame:
    """Price per $100 face (eq. 3.7) for each column's keyword arguments of model.price."""
    return build_table(bcy_grid, columns, model.price)


def dcb_table(bcy_grid: Sequence[float], columns: dict[str, dict]) -> pd.DataFrame:
    """DCB (eq. 3.9) for each column's keyword arguments of model.dcb."""
    return build_table(bcy_grid, columns, model.dcb)


def published_frame(table: dict, columns: Sequence, labels: Sequence[str]) -> pd.DataFrame:
    """Published table dict {BCY0: values} as a DataFrame with the given column labels."""
    frame = pd.DataFrame.from_dict(table, orient="index", columns=list(labels))
    frame.index.name = "BCY0"
    assert len(columns) == len(labels)
    return frame


def compare_to_published(computed: pd.DataFrame, published: pd.DataFrame,
                         decimals: int | dict[str, int]) -> pd.DataFrame:
    """Cell-by-cell comparison at printed precision (Python round(), half to even).

    Returns a long table with computed (full precision), rounded, published and a boolean match.
    Rows of `published` select the rows of `computed`.
    """
    rows = []
    for bcy in published.index:
        for col in published.columns:
            d = decimals[col] if isinstance(decimals, dict) else decimals
            value = float(computed.loc[bcy, col])
            rounded = round(value, d)
            pub = float(published.loc[bcy, col])
            rows.append({"BCY0": bcy, "column": col, "computed": value, "rounded": rounded,
                         "published": pub, "match": rounded == pub})
    return pd.DataFrame(rows)


def table_c1(bcy_grid: Sequence[float], c: float = 10.0, r: float = 0.044, sigma: float = 0.5,
             alpha: float = 1.0, horizons: Sequence[float] = (1.0, 5.0, 10.0),
             base_t: float = 5.0) -> pd.DataFrame:
    """Table C.1: price, DCB at base_t and 2*Phi(-DCB) at each horizon."""
    rows = []
    for b in bcy_grid:
        row = {"price": model.price(b, c=c, r=r, sigma=sigma, alpha=alpha),
               "dcb_T5": model.dcb(b, sigma=sigma, t=base_t)}
        for t in horizons:
            row[f"p_T{int(t)}"] = model.breach_prob(b, sigma=sigma, t=t)
        rows.append(row)
    return pd.DataFrame(rows, index=pd.Index(list(bcy_grid), name="BCY0"))
