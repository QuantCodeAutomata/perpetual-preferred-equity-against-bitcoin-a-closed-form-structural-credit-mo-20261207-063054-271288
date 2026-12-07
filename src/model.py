"""Canonical closed-form model (Fairbanks 2026, Appendix D.3 / D.4).

Public signatures (pure standard library, deterministic, no I/O):
    price(bcy, c=10.0, r=0.044, sigma=0.50, alpha=1.0, v_b=None) -> float   # eq. (3.7)/(3.8) = (D.1)
    dcb(bcy, sigma=0.50, t=5.0) -> float                                      # eq. (3.9) = (D.2)
    breach_prob(bcy, sigma=0.50, t=5.0) -> float                              # eq. (A.14) = (D.3)
    beta(r, sigma) -> float                                                   # eq. (3.5)
    breach_factor(bcy, r, sigma, v_b_over_c) -> float                         # eq. (3.6)
"""

import math


def beta(r: float = 0.044, sigma: float = 0.50) -> float:
    """Discount exponent beta = 2r / sigma^2, eq. (3.5)."""
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    return 2.0 * r / sigma ** 2


def breach_factor(bcy: float, r: float = 0.044, sigma: float = 0.50, kappa: float = 1.0) -> float:
    """Breach factor (V_B / V_0)^beta, eq. (3.6), with V_0 = bcy*c and V_B = kappa*c."""
    if bcy < kappa:
        raise ValueError("below the coverage barrier: V_0 < V_B")
    return (kappa / bcy) ** beta(r, sigma)


def price(bcy: float, c: float = 10.0, r: float = 0.044, sigma: float = 0.50,
          alpha: float = 1.0, v_b: float | None = None) -> float:
    """Closed-form price per $100 face value, eq. (3.7).

    bcy is stated at the kappa = 1 barrier convention (V_0 = bcy * c). When v_b is None the barrier is
    one forward year of the dividend, V_B = c (eq. 3.3). The published reference listing defines V_0
    only inside the ``v_b is None`` branch, which makes its own test vector price(5, v_b=20.0) fail;
    V_0 = bcy * c is therefore set unconditionally (Sec. 2.4: BCY = V_0 / C).
    """
    v_0 = bcy * c
    if v_b is None:
        v_b = c
    if v_0 < v_b:
        raise ValueError("below the coverage barrier: V_0 < V_B")
    breach = (v_b / v_0) ** beta(r, sigma)  # eq. (3.6)
    recovery = (1.0 - alpha) * v_b  # eq. (3.4)
    return (c / r) * (1.0 - breach) + recovery * breach


def dcb(bcy: float, sigma: float = 0.50, t: float = 5.0) -> float:
    """Distance-to-Coverage-Breach ln(BCY)/(sigma*sqrt(T)), eq. (3.9). Drift-free by construction."""
    if bcy < 1.0:
        raise ValueError("below the coverage barrier: BCY < 1")
    return math.log(bcy) / (sigma * math.sqrt(t))


def breach_prob(bcy: float, sigma: float = 0.50, t: float = 5.0) -> float:
    """Drift-free breach probability 2*Phi(-DCB) = erfc(DCB/sqrt(2)), eq. (A.14)."""
    return math.erfc(dcb(bcy, sigma, t) / math.sqrt(2.0))
