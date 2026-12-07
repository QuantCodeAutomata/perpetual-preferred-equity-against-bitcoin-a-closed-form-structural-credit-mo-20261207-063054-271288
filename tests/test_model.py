"""Unit tests of the canonical closed-form model (App. D) and the table generators."""

import math

import pytest

from src import config as C
from src import model, paper_tables as P, tables as T


def test_published_test_vectors():
    assert round(model.price(5), 3) == 98.296
    assert round(model.price(5, v_b=20.0), 3) == 62.657
    assert round(model.dcb(10), 3) == 2.059
    assert round(model.breach_prob(2, t=1.0), 4) == 0.1657


def test_price_at_barrier_is_recovery():
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert model.price(1, alpha=alpha) == pytest.approx((1 - alpha) * 10.0, abs=1e-12)


def test_domain_errors_below_barrier():
    with pytest.raises(ValueError):
        model.price(0.99)
    with pytest.raises(ValueError):
        model.dcb(0.5)
    with pytest.raises(ValueError):
        model.price(1.5, v_b=20.0)


def test_price_increasing_concave_and_below_asymptote():
    grid = [1 + 0.5 * i for i in range(100)]
    p = [model.price(b) for b in grid]
    assert all(b > a for a, b in zip(p, p[1:]))
    assert all((p[i + 1] - p[i]) < (p[i] - p[i - 1]) for i in range(1, len(p) - 1))
    assert max(p) < 10.0 / 0.044


def test_breach_factor_doubling_ratio():
    ratio = model.breach_factor(20) / model.breach_factor(10)
    assert ratio == pytest.approx(2 ** (-0.352), rel=1e-12)
    assert 0.78 < ratio < 0.79


def test_breach_prob_equals_two_phi_and_limits():
    from scipy.stats import norm
    for b in (1.5, 2, 10, 50):
        assert model.breach_prob(b) == pytest.approx(2 * norm.cdf(-model.dcb(b)), rel=1e-12)
    assert model.breach_prob(1) == 1.0


def test_dcb_scaling_in_t_and_sigma():
    assert model.dcb(7, t=5) / model.dcb(7, t=1) == pytest.approx(1 / math.sqrt(5))
    assert model.dcb(7, sigma=0.4) / model.dcb(7, sigma=0.5) == pytest.approx(1.25)


def test_dividend_scaling_of_price():
    assert model.price(5, c=20.0) == pytest.approx(2 * model.price(5))


def test_kappa_rescaling_identity():
    for kappa in (0.5, 2.0):
        for bcy in (2.0, 5.0, 17.3):
            assert model.price(bcy, v_b=kappa * 10.0) == pytest.approx(model.price(bcy / kappa), rel=1e-12)


def test_price_decreases_in_sigma_and_r():
    assert model.price(10, sigma=0.6) < model.price(10) < model.price(10, sigma=0.4)
    assert model.price(10, r=0.08) < model.price(10, r=0.044) < model.price(10, r=0.03)


def test_all_published_tables_reproduce():
    c1 = T.table_c1(C.BCY_GRID_C1)
    dec = {"price": 3, "dcb_T5": 3, "p_T1": 4, "p_T5": 4, "p_T10": 4}
    cmp = T.compare_to_published(c1, T.published_frame(P.TABLE_C1, P.TABLE_C1_COLUMNS, P.TABLE_C1_COLUMNS), dec)
    assert cmp["match"].all() and len(cmp) == 30
