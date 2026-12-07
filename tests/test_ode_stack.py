"""Tests of the ODE verification, multi-tranche stack and first-passage simulation."""

import numpy as np
import pytest

from data.generate_synthetic import generate_barrier_hit_times
from src import first_passage as fp
from src import model, ode_checks as O, stack as S


def test_ode_residual_zero_and_boundaries():
    assert O.ode_residual() == 0
    bc = O.boundary_conditions()
    assert str(bc["F_at_barrier"]) == "R"
    assert str(bc["limit_at_infinity"]) == "C/r"


def test_asymptote_shares_and_sigma_star():
    assert O.asymptote_share(50) == pytest.approx(0.7477, abs=5e-5)
    assert O.asymptote_share(50, sigma=0.4) == pytest.approx(0.8837, abs=5e-5)
    assert O.asymptote_share(50, sigma=0.6) == pytest.approx(0.6157, abs=5e-5)
    assert O.sigma_star(0.044) == pytest.approx(0.2966, abs=1e-4)
    assert O.eventual_breach_prob(5, 0.044, 0.5) == 1.0
    assert O.eventual_breach_prob(5, 0.044, 0.2) < 1.0


@pytest.mark.parametrize("divs", [(4, 3, 3), (2, 2, 6), (5, 5)])
def test_propositions(divs):
    for cov in (2.0, 10.0, 50.0):
        s = S.stack_quantities(list(divs), cov)
        assert s["price"][0] > divs[0] / sum(divs) * s["composite"][0]
        lhs, rhs = S.seniority_value(list(divs), cov)
        assert lhs == pytest.approx(rhs, abs=1e-10) and lhs > 0
        for kappa in (0.5, 1.0, 2.0):
            if cov < kappa:
                continue
            sk = S.stack_quantities(list(divs), cov, kappa=kappa)
            assert sk["q"][0] / sk["q"][-1] == pytest.approx((sk["D"][0] / sk["D"][-1]) ** model.beta())


def test_single_tranche_reduces_to_model():
    s = S.stack_quantities([10.0], 7.0)
    assert s["price"][0] == pytest.approx(model.price(7.0))
    assert s["dcb"][0] == pytest.approx(model.dcb(7.0))


def test_volatility_derivative_matches_finite_difference():
    s = S.stack_quantities([4, 3, 3], 5.0)
    h = 1e-5
    up, dn = (S.stack_quantities([4, 3, 3], 5.0, sigma=0.5 + e) for e in (h, -h))
    fd = (up["q"] - dn["q"]) / (2 * h)
    assert np.allclose(fd, S.dq_dsigma(s["bcy"], 0.044, 0.5), rtol=1e-6)
    assert np.all(S.dq_dsigma(s["bcy"], 0.044, 0.5) > 0)


def test_vega_peak_at_one_over_beta():
    length = np.linspace(0.01, 8, 80001)
    peak = length[np.argmax(S.vega_magnitude(1.0, length, 0.044, 0.5))]
    assert peak == pytest.approx(1 / model.beta(), abs=1e-3)


def test_nested_breach_ordering_on_paths():
    rng = np.random.default_rng(1)
    s = S.stack_quantities([4, 3, 3], 3.0)
    tau = generate_barrier_hit_times(s["K"], 30.0, 0.044, 0.5, 1 / 50, 10.0, 2000, rng)
    assert np.all(tau[:, 1:] <= tau[:, :-1])


def test_closed_form_first_passage_zero_drift_matches_dcb():
    x0 = np.log(5.0)
    assert fp.finite_horizon_hit_prob(x0, 0.0, 0.5, 5.0) == pytest.approx(model.breach_prob(5, t=5.0), rel=1e-9)


def test_mc_zero_drift_hit_prob_close_to_closed_form():
    rng = np.random.default_rng(2)
    out = fp.mc_hit_prob(np.log(2.0), 0.0, 0.5, [1.0, 5.0], 1 / 250, 40_000, rng, bridge=True)
    for t, (p, se) in out.items():
        assert abs(p - model.breach_prob(2, t=t)) < 4 * se


def test_mc_breach_factor_close_to_closed_form():
    rng = np.random.default_rng(3)
    res = fp.mc_breach_factor_and_price(5.0, 0.044, 0.5, 10.0, 1.0, 1 / 50, 100.0, 40_000, rng, bridge=True)
    assert abs(res["breach_factor"] - res["closed_form_breach_factor"]) < 4 * res["breach_factor_se"]
