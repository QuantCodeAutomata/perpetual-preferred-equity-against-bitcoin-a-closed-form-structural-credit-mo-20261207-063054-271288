"""Symbolic verification of the perpetual-claim ODE and boundary cases (App. B, Sec. 4.6)."""

import math

import sympy as sp

from src import model


def _symbols() -> tuple[sp.Symbol, ...]:
    C, r, sigma, V, V_B = sp.symbols("C r sigma V V_B", positive=True)
    R = sp.Symbol("R", nonnegative=True)
    return C, r, sigma, V, V_B, R


def closed_form_symbolic() -> tuple[sp.Expr, tuple[sp.Symbol, ...]]:
    """F(V) = C/r + (R - C/r) (V_B/V)^beta with beta = 2r/sigma^2, eq. (B.11) = (3.7)."""
    C, r, sigma, V, V_B, R = _symbols()
    beta = 2 * r / sigma ** 2
    F = C / r + (R - C / r) * (V_B / V) ** beta
    return F, (C, r, sigma, V, V_B, R)


def ode_residual() -> sp.Expr:
    """Residual 1/2 sigma^2 V^2 F'' + r V F' - r F + C of the ODE (B.2) for the closed form; simplified."""
    F, (C, r, sigma, V, V_B, R) = closed_form_symbolic()
    residual = (sp.Rational(1, 2) * sigma ** 2 * V ** 2 * sp.diff(F, V, 2)
                + r * V * sp.diff(F, V) - r * F + C)
    return sp.simplify(sp.powsimp(sp.expand(residual), force=True))


def boundary_conditions() -> dict[str, sp.Expr]:
    """F(V_B) and lim_{V->oo} F(V), eq. (B.7)."""
    F, (C, r, sigma, V, V_B, R) = closed_form_symbolic()
    return {"F_at_barrier": sp.simplify(F.subs(V, V_B)),
            "limit_at_infinity": sp.simplify(sp.limit(F, V, sp.oo))}


def asymptote(c: float, r: float) -> float:
    """Perpetuity value c/r."""
    return c / r


def asymptote_share(bcy: float, c: float = 10.0, r: float = 0.044, sigma: float = 0.5,
                    alpha: float = 1.0) -> float:
    """Price as a fraction of the perpetuity asymptote c/r."""
    return model.price(bcy, c=c, r=r, sigma=sigma, alpha=alpha) / asymptote(c, r)


def sigma_star(r: float) -> float:
    """Eventual-breach volatility threshold sqrt(2r) (App. B.4)."""
    return math.sqrt(2.0 * r)


def eventual_breach_prob(bcy: float, r: float, sigma: float) -> float:
    """P(tau < inf) = min(1, (V_B/V_0)^(beta-1)) for risk-neutral GBM hitting a lower barrier.

    Standard first-passage result: the log-drift is r - sigma^2/2 and P = exp(-2 nu X0 / sigma^2) for
    nu > 0, which equals BCY^-(beta-1); it is one when nu <= 0, i.e. sigma^2 >= 2r.
    """
    if bcy < 1.0:
        raise ValueError("below the coverage barrier: BCY < 1")
    return min(1.0, bcy ** (-(model.beta(r, sigma) - 1.0)))
