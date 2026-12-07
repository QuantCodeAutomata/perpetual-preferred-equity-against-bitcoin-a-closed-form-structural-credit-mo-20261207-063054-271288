# Guide for coding agents

Implements Fairbanks (2026), "Perpetual Preferred Equity Against Bitcoin: A Closed-Form Structural Credit Model":
closed-form price (eqs. 3.7/3.8), Distance-to-Coverage-Breach (eq. 3.9), drift-free breach probability (eq. A.14),
the multi-tranche stack (Section 5) and Monte Carlo checks of Appendix A. No market data is used.

## Layout
- `src/` flat modules; `src/config.py` holds every parameter (module-level variables, each with a source note).
- `data/generate_synthetic.py` simulates GBM first-passage times; there is no market-data loader.
- `exp/exp1.py` … `exp/exp11.py` experiments; `exp/common.py` saves tables/metrics/figures to `results/`.
- `tests/` pytest unit and integration tests; `results/` aggregate tables, metrics and `.png` figures plus `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest` (equivalently `python -m pytest -m "not market_data"`; no market-data tests exist)
- Experiment (full paper configuration): `python -m exp.exp<N>` for N in 1…11; `exp10` takes about 17 minutes.
- Everything: `bash reproduce.sh`

## Conventions
- Parameters only in `src/config.py`; synthetic data only through `data/generate_synthetic.py`.
- Public function signatures of `src/model.py` (`price`, `dcb`, `breach_prob`) follow the paper's Appendix D reference implementation.
- No time series, `.html` files or caches are written to the repository; results hold aggregate tables and static figures.
- Any API keys would live in an uncommitted `.env`; none are required.
- Rerunning an experiment overwrites its files in `results/`; the numbers and verdicts in `results/RESULTS.md` must then be
  checked against the new files and updated by hand.
