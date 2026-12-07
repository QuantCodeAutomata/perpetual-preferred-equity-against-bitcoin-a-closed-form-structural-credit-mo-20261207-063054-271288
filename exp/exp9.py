"""Exp 9: multi-tranche preferred stack, Propositions 1-3, volatility corollary and n = 1 reduction (Sec. 5)."""

import numpy as np
import pandas as pd

from data.generate_synthetic import generate_barrier_hit_times
from exp.common import plt, save_figure, save_metrics, save_table
from src import config as C
from src import model, stack as S


def stack_table() -> pd.DataFrame:
    """Per-tranche quantities for every test stack and whole-stack coverage (base-case kappa = 1)."""
    rows = []
    for divs in C.STACKS:
        for cov in C.STACK_COVERAGES:
            s = S.stack_quantities(list(divs), cov)
            for i in range(len(divs)):
                rows.append({"stack": str(divs), "coverage": cov, "tranche": i + 1, "c_i": divs[i],
                             "D_i": s["D"][i], "K_i": s["K"][i], "BCY_i": s["bcy"][i], "q_i": s["q"][i],
                             "price": s["price"][i], "dcb": s["dcb"][i]})
    return pd.DataFrame(rows)


def propositions() -> pd.DataFrame:
    """Propositions 1-3 on every stack of at least two tranches and every coverage level."""
    rows = []
    for divs in C.STACKS:
        if len(divs) < 2:
            continue
        for cov in C.STACK_COVERAGES:
            s = S.stack_quantities(list(divs), cov)
            pro_rata = divs[0] / sum(divs) * s["composite"][0]
            lhs, rhs = S.seniority_value(list(divs), cov)
            ratio_dev = 0.0
            for kappa in C.STACK_KAPPAS:
                if cov < kappa:  # reserve must sit above the most junior barrier K_n = kappa*C
                    continue
                sk = S.stack_quantities(list(divs), cov, kappa=kappa)
                n = len(divs)
                for i in range(n):
                    for j in range(n):
                        expected = (sk["D"][i] / sk["D"][j]) ** model.beta()
                        ratio_dev = max(ratio_dev, abs(sk["q"][i] / sk["q"][j] - expected))
            rows.append({"stack": str(divs), "coverage": cov, "P1": s["price"][0], "pro_rata": pro_rata,
                         "prop1_holds": bool(s["price"][0] > pro_rata), "seniority_value": lhs,
                         "seniority_closed_form": rhs, "prop2_abs_error": abs(lhs - rhs),
                         "prop2_strictly_positive": bool(lhs > 0.0), "prop3_max_ratio_deviation": ratio_dev,
                         "barriers_ordered": bool(np.all(np.diff(s["K"]) > 0)),
                         "coverages_ordered": bool(np.all(np.diff(s["bcy"]) < 0))})
    return pd.DataFrame(rows)


def nested_breach() -> dict[str, float]:
    """Monte Carlo check that tau_n <= ... <= tau_1 on every simulated path, for each stack."""
    rng = np.random.default_rng(C.STACK_MC_SEED)
    violations = 0
    paths = 0
    hit_fraction = []
    for divs in C.STACKS:
        s = S.stack_quantities(list(divs), C.STACK_MC_COVERAGE)
        v0 = C.STACK_MC_COVERAGE * sum(divs)
        tau = generate_barrier_hit_times(s["K"], v0, C.R_BASE, C.SIGMA_BASE, C.STACK_MC_DT, C.STACK_MC_T,
                                       C.STACK_MC_PATHS, rng)
        violations += int((tau[:, 1:] > tau[:, :-1]).sum())  # tau_{i+1} must not exceed tau_i
        paths += tau.shape[0]
        hit_fraction.append(float(np.isfinite(tau[:, 0]).mean()))
    return {"paths_total": paths, "violations": violations, "senior_hit_fraction_min": min(hit_fraction)}


def volatility_corollary() -> tuple[pd.DataFrame, dict[str, float]]:
    """Finite-difference dP_i/dsigma against the analytic derivative, sign and vega-peak checks."""
    rows = []
    for divs in C.STACKS:
        for cov in (5.0, 20.0):
            for sigma in C.STACK_SIGMA_GRID:
                h = C.STACK_FD_STEP
                up = S.stack_quantities(list(divs), cov, sigma=sigma + h)
                dn = S.stack_quantities(list(divs), cov, sigma=sigma - h)
                s0 = S.stack_quantities(list(divs), cov, sigma=sigma)
                fd = (up["price"] - dn["price"]) / (2 * h)
                analytic = -(s0["c"] / C.R_BASE) * S.dq_dsigma(s0["bcy"], C.R_BASE, sigma)
                for i in range(len(divs)):
                    rows.append({"stack": str(divs), "coverage": cov, "sigma": sigma, "tranche": i + 1,
                                 "dP_dsigma_fd": fd[i], "dP_dsigma_analytic": analytic[i],
                                 "dq_dsigma_positive": bool(S.dq_dsigma(s0["bcy"], C.R_BASE, sigma)[i] > 0)})
    table = pd.DataFrame(rows)
    length = np.linspace(0.01, 8.0, 80001)
    peak = float(length[np.argmax(S.vega_magnitude(1.0, length, C.R_BASE, C.SIGMA_BASE))])
    # ordering of the vega magnitude across the tranches of one stack flips with coverage
    orderings = {}
    for cov in C.STACK_COVERAGES:
        s = S.stack_quantities(list(C.STACKS[1]), cov)
        orderings[str(cov)] = [int(i) + 1 for i in np.argsort(-S.vega_magnitude(
            s["c"], np.log(s["bcy"]), C.R_BASE, C.SIGMA_BASE))]
    metrics = {
        "dP_dsigma_negative_all": bool((table["dP_dsigma_analytic"] < 0).all() and (table["dP_dsigma_fd"] < 0).all()),
        "dq_dsigma_positive_all": bool(table["dq_dsigma_positive"].all()),
        "fd_vs_analytic_max_abs_error": float((table["dP_dsigma_fd"] - table["dP_dsigma_analytic"]).abs().max()),
        "vega_peak_L": peak, "vega_peak_expected_1_over_beta": 1.0 / model.beta(),
        "vega_ordering_by_coverage_stack_4_3_3": orderings,
    }
    return table, metrics


def n1_reduction() -> dict[str, float]:
    """A single-tranche stack reproduces eq. (3.8) and eq. (3.9)."""
    dev_p = dev_d = 0.0
    for cov in C.BCY_GRID:
        s = S.stack_quantities([C.C_BASE], float(cov))
        dev_p = max(dev_p, abs(s["price"][0] - model.price(cov)))
        dev_d = max(dev_d, abs(s["dcb"][0] - model.dcb(cov)))
        assert s["K"][0] == C.C_BASE
    return {"n1_price_max_abs_error": dev_p, "n1_dcb_max_abs_error": dev_d}


def plot_vega() -> None:
    length = np.linspace(0.0, 8.0, 400)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(length, S.vega_magnitude(1.0, length, C.R_BASE, C.SIGMA_BASE), label="c_i L e^{-beta L}, c_i = 1")
    ax.axvline(1.0 / model.beta(), color="gray", ls="--", label=f"L = 1/beta = {1 / model.beta():.2f}")
    ax.set_xlabel("L_i = ln(BCY_i)")
    ax.set_ylabel("Vega magnitude (up to 4/sigma^3)")
    ax.set_title("Tranche volatility sensitivity peaks at L = 1/beta")
    ax.legend()
    save_figure(fig, "exp9_vega_magnitude")


def main() -> None:
    table = stack_table()
    props = propositions()
    vol_table, vol_metrics = volatility_corollary()
    nested = nested_breach()
    n1 = n1_reduction()
    save_table(table, "exp9_stack_quantities", index=False)
    save_table(props, "exp9_propositions", index=False)
    save_table(vol_table, "exp9_volatility_corollary", index=False)
    plot_vega()
    metrics = {
        "nested_breach": nested, "n1_reduction": n1, "volatility": vol_metrics,
        "prop1_strict_all": bool(props["prop1_holds"].all()),
        "prop1_min_margin": float((props["P1"] - props["pro_rata"]).min()),
        "prop2_max_abs_error": float(props["prop2_abs_error"].max()),
        "prop2_strictly_positive_all": bool(props["prop2_strictly_positive"].all()),
        "prop3_max_ratio_deviation": float(props["prop3_max_ratio_deviation"].max()),
        "barriers_and_coverages_ordered": bool(props["barriers_ordered"].all() and props["coverages_ordered"].all()),
        "stacks_checked": len(C.STACKS), "coverages_checked": len(C.STACK_COVERAGES),
    }
    save_metrics(metrics, "exp9_metrics")
    print(props.to_string(index=False))
    print(metrics)
    assert nested["violations"] == 0 and metrics["prop1_strict_all"]


if __name__ == "__main__":
    main()
