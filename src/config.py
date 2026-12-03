"""Experiment parameters for the replication of 'Forecasting market states'.

All values come from the paper (Procacci and Aste, 2019). The ``*_RUN``
variables are the reduced counts used when the full configuration would not
finish within the allotted time; the ``*_PAPER`` sibling keeps the value
reported in the paper and is selected by ``--full`` in each experiment.
"""

from __future__ import annotations

# ------------------------------------------------------------
# Dataset (Section 1, paragraph just before Section 2)
# ------------------------------------------------------------
START_DATE = "1995-01-02"  # paper: 02/01/1995
END_DATE = "2015-12-31"  # paper: 31/12/2015
BASKET_SIZE = 100  # paper: 100 stocks per basket, chosen at random

# ------------------------------------------------------------
# Experiment 1 - ICC clustering, Section 2
# ------------------------------------------------------------
K_CLUSTERS = 2  # paper: K = 2 clusters
GAMMA_SPARSE = 16.0  # paper: gamma = 16 for ICC Sparse (a)
GAMMA_FULL = 14.7  # paper: gamma = 14.7 for ICC Full (b)
GAMMA_ZERO = 0.0  # ICC without temporal consistency (c, d)
MAX_ITER_ICC = 15  # not specified in the paper; convergence cap
TOL_SWITCH = 2  # not specified in the paper; convergence tolerance
ICC_N_INIT = 3  # random restarts for ICC; not specified in the paper

# Robustness resampling counts (Tables 1, 2, 4, 5 use 100 resamplings).
N_RESAMPLES_PAPER = 100
N_RESAMPLES_RUN = 20  # reduced to fit the replication's time limit

# ------------------------------------------------------------
# Experiment 2 - TMFG-LoGo vs Ridge, Section 3
# ------------------------------------------------------------
TEST_SET_START = "2007-12-31"  # paper: test set from 31/12/2007 to 31/12/2015
TRAIN_END = "2007-12-30"  # paper: train set ends 30/12/2007
TRAIN_WINDOW_Q = 500  # paper: q = 500 observations preceding the test set
RIDGE_N_FOLDS = 5  # not specified in the paper; standard CV fold count
RIDGE_LAMBDAS = None  # if None, src.ridge.DEFAULT_LAMBDAS is used

# ------------------------------------------------------------
# Experiment 3 - Forecasting, Section 4
# ------------------------------------------------------------
TRAIN_FRACTION = 0.65  # paper: first 65% of the data
DELTA_WINDOW = 24  # paper main text: Delta = 24 days (Figure 4 caption says 28)
FORECAST_HORIZON = 1  # paper: one step ahead, K_{t+1}
THRESHOLD_ICC = 0.54  # paper: cross-validation on train set
THRESHOLD_BASELINE = 0.61  # paper: cross-validation on train set
THRESHOLD_CV_GRID = (0.30, 0.70, 0.01)  # (start, stop, step) for cross-validated cut-off
SIGNIFICANCE_LEVEL = 0.01  # paper: hypergeometric significance of TNR

# ------------------------------------------------------------
# Random seed for reproducibility of the resampling.
# ------------------------------------------------------------
SEED = 20250101


__all__ = [n for n in dir() if n.isupper() and not n.startswith("_")]
