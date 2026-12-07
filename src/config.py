"""All experiment parameters (Fairbanks 2026, arXiv:2612.07739).

Every value is a module-level variable; the comment gives meaning, unit and source.
"""

# ---------------------------------------------------------------- base case (Sec. 3.5, 4, App. C.1, D.1)
C_BASE = 10.0  # dividend, $ per year per $100 face value (Sec. 3.5)
R_BASE = 0.044  # continuously compounded risk-free rate, 1/year (Sec. 4)
SIGMA_BASE = 0.50  # annualised reserve volatility (Sec. 4)
ALPHA_BASE = 1.0  # recovery-loss fraction, zero recovery (Sec. 3.4)
T_BASE = 5.0  # base reporting horizon, years (Sec. 3.6)
KAPPA_BASE = 1.0  # barrier convention, forward years of dividend (Sec. 2.5, 3.4)

# ---------------------------------------------------------------- shared grids (Sec. 4)
BCY_GRID = [1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50]  # Bitcoin Coverage Years grid, years of forward dividend
ALPHA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]  # Table 1 recovery-loss fractions
SIGMA_GRID = [0.40, 0.50, 0.60]  # Table 2 volatilities
R_GRID = [0.03, 0.044, 0.06, 0.08]  # Table 3 discount rates
T_GRID = [1.0, 3.0, 5.0, 10.0]  # Table 4 horizons, years
KAPPA_GRID = [0.5, 1.0, 2.0]  # Table 5 barrier conventions
BCY_GRID_C1 = [1, 2, 5, 10, 20, 50]  # Table C.1 grid (App. C.1)
T_GRID_C1 = [1.0, 5.0, 10.0]  # Table C.1 breach-probability horizons, years
C_SCALING_CHECK = [5.0, 20.0]  # alternative dividends for the scaling property (App. C.1)

# ---------------------------------------------------------------- exp 1: reference implementation (App. D.5)
BCY_PLOT_MAX = 50.0  # upper end of dense BCY grid for the Figure 1 analog
BCY_PLOT_POINTS = 491  # number of points of the dense grid (step 0.1 from 1 to 50)
DOUBLING_BCY = [2, 5, 10, 25]  # coverage levels used for the breach-factor doubling check (Sec. 4.2 base case)

# ---------------------------------------------------------------- exp 2: ODE and boundary cases (App. B, Sec. 4.6)
BCY_DEEP = [50.0, 100.0, 500.0, 1000.0, 1.0e4, 1.0e6]  # deep-coverage limit grid, not specified in the paper
SIGMA_LOW_VOL = [0.40, 0.10, 0.01, 0.001]  # low-volatility limit grid, not specified in the paper
SIGMA_HIGH_VOL = [0.60, 1.0, 2.0, 10.0]  # high-volatility limit grid, not specified in the paper
EB_BCY0 = 2.0  # starting coverage for the eventual-breach Monte Carlo, not specified in the paper
EB_SIGMAS = [0.20, 0.25, 0.35, 0.50]  # volatilities below/above sigma* for the eventual-breach check
EB_T_MAX = 200.0  # truncation horizon of the eventual-breach simulation, years
EB_DT = 1.0 / 50.0  # simulation step, years
EB_N_PATHS = 100_000  # Monte Carlo paths
EB_SEED = 20260201  # RNG seed

# ---------------------------------------------------------------- exp 7: barrier convention (Sec. 4.5)
KAPPA_IDENTITY_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]  # kappa values for the rescaling-identity check, not specified in the paper
BCY_DENSE_START = 1.0  # dense BCY grid start for the identity check
BCY_DENSE_STOP = 50.0  # dense BCY grid end
BCY_DENSE_STEP = 0.1  # dense BCY grid step

# ---------------------------------------------------------------- exp 8: comparative statics (Sec. 4.7, Table 6)
FD_STEP_BCY = 0.01  # central finite-difference step in BCY, not specified in the paper
FD_STEP_SIGMA = 0.001  # step in sigma, not specified in the paper
FD_STEP_R = 0.0001  # step in r (1 bp), not specified in the paper
FD_STEP_ALPHA = 0.01  # step in alpha, not specified in the paper
STAR_BCY_GRID_N = 97  # points of the BCY grid on [2, 50] for the starred cell (step 0.5)
STAR_R_GRID_N = 51  # points of the r grid on [3%, 8%] for the starred cell
STAR_BCY_RANGE = (2.0, 50.0)  # Sec. 4.7
STAR_R_RANGE = (0.03, 0.08)  # Sec. 4.7

# ---------------------------------------------------------------- exp 9: multi-tranche stack (Sec. 5)
STACKS = [(5.0, 5.0), (4.0, 3.0, 3.0), (2.0, 2.0, 6.0), (1.0, 1.5, 2.0, 2.5, 3.0)]  # dividend vectors c_i, $ per $100 face, senior first; not in the paper
STACK_COVERAGES = [2.0, 5.0, 10.0, 20.0, 50.0]  # whole-stack coverage V0/C, not in the paper
STACK_KAPPAS = [0.5, 1.0, 2.0]  # barrier conventions for Proposition 3
STACK_SIGMA_GRID = [0.40, 0.50, 0.60]  # volatilities for the corollary check
STACK_FD_STEP = 1.0e-5  # finite-difference step in sigma for the vega check
STACK_MC_PATHS = 100_000  # Monte Carlo paths for the nested-breach check, not specified in the paper
STACK_MC_DT = 1.0 / 250.0  # step in years (daily), not specified in the paper
STACK_MC_T = 20.0  # simulation horizon, years, not specified in the paper
STACK_MC_COVERAGE = 5.0  # whole-stack coverage V0/C used in the simulation
STACK_MC_SEED = 20260202  # RNG seed

# ---------------------------------------------------------------- exp 10: first-passage Monte Carlo (App. A)
MC_BCY_GRID = [2, 5, 10, 20, 50]  # App. A / Table C.1 coverage levels
MC_T_GRID = [1.0, 5.0, 10.0]  # horizons, years
MC_MU_GRID = [0.0, 0.10, 0.30]  # physical drifts, 1/year (App. A.3)
MC_N_PATHS_PERPETUAL = 200_000  # paths for the breach factor / price (paper gives no protocol)
MC_DT_PERPETUAL = 1.0 / 100.0  # step for the perpetual expectation, years
MC_T_MAX = 200.0  # truncation horizon of the perpetual expectation, years
MC_N_PATHS_FINITE = 400_000  # paths for finite-horizon first-passage probabilities
MC_DT_FINITE = 1.0 / 250.0  # step for finite-horizon runs, years
MC_N_PATHS_BIAS = 100_000  # paths per step size in the discretisation-bias study
MC_DT_BIAS = [1.0 / 250.0, 1.0 / 1000.0, 1.0 / 4000.0]  # step sizes of the bias study, years
MC_CHUNK = 50_000  # paths per simulation chunk (memory)
MC_SEED = 20260203  # RNG seed
MC_Z_BAND = 2.0  # closed form must lie within this many standard errors
