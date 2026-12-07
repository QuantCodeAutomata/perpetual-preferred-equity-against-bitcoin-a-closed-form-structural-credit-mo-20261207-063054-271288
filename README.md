# Perpetual Preferred Equity Against Bitcoin: A Closed-Form Structural Credit Model

Paper: Jackson Fairbanks (2026), *Perpetual Preferred Equity Against Bitcoin: A Closed-Form Structural Credit Model*.

This repository implements the paper's closed-form price of a perpetual preferred equity secured by a Bitcoin reserve
(eqs. 3.7/3.8), the Distance-to-Coverage-Breach (eq. 3.9), the drift-free breach probability 2Φ(−DCB) (eq. A.14), the
multi-tranche extension (Section 5), and verifies them against the paper's tables, appendices and Monte Carlo
first-passage simulations. The model is purely structural: no market data is used, so there is no `data_loader.py`
and no API key is needed. Synthetic reserve paths (geometric Brownian motion) are generated in
`data/generate_synthetic.py`.

## Layout

- `src/` – model (`model.py`), published tables (`paper_tables.py`, `tables.py`), ODE verification (`ode_checks.py`),
  comparative statics (`statics.py`), multi-tranche stack (`stack.py`), first-passage formulas and Monte Carlo
  estimators (`first_passage.py`), all parameters (`config.py`).
- `data/generate_synthetic.py` – simulation of GBM first-passage times.
- `exp/` – one script per experiment.
- `tests/` – pytest unit and integration tests.
- `results/` – aggregate tables (`.csv`, `.json`), static figures (`.png`) and `RESULTS.md`.

## Experiments

| Script | Content |
|---|---|
| `exp.exp1` | Reference implementation, Appendix D.5 test vectors, Tables 1–5 and C.1 cells, Figure 1 analog |
| `exp.exp2` | ODE solution, boundary conditions, four boundary cases, eventual-breach threshold (Appendix B, Section 4.6) |
| `exp.exp3` | Table 1: recovery fraction α |
| `exp.exp4` | Table 2 and Figure 3: volatility σ |
| `exp.exp5` | Table 3: discount rate r |
| `exp.exp6` | Table 4: horizon T |
| `exp.exp7` | Table 5: barrier convention κ |
| `exp.exp8` | Table 6: comparative statics |
| `exp.exp9` | Section 5: multi-tranche stack, Propositions 1–3, volatility corollary |
| `exp.exp10` | Appendix A: Monte Carlo of the first-passage machinery (about 17 minutes on one CPU core) |
| `exp.exp11` | Table C.1 and Figure C.1: integrated worked example |

All experiments run in the paper's full configuration; none is reduced.

## Usage

```bash
pip install -r requirements.txt
python -m pytest -m "not market_data"     # tests (no market-data tests exist)
python -m exp.exp1                        # likewise exp2 ... exp11
bash reproduce.sh                         # tests plus every experiment
```

Findings and the comparison with the paper are in `results/RESULTS.md`.
