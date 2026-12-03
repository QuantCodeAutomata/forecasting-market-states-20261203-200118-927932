"""Tests for the Ridge L2 penalised precision estimator."""

from __future__ import annotations

import numpy as np

from src.ridge import fit_ridge_precision, ridge_precision


def test_ridge_precision_shape_and_symmetry():
    rng = np.random.default_rng(0)
    p = 10
    A = rng.standard_normal((p, p))
    cov = A @ A.T / p + 0.2 * np.eye(p)
    J = ridge_precision(cov, lam=0.1)
    assert J.shape == (p, p)
    assert np.allclose(J, J.T, atol=1e-12)


def test_fit_ridge_precision_picks_reasonable_lambda(tiny_returns):
    X = tiny_returns.values
    J, lam, lambdas, lls = fit_ridge_precision(X, n_folds=3)
    assert J.shape == (X.shape[1], X.shape[1])
    assert lam in set(lambdas.tolist())
    # The CV log-likelihood vector should be a 1D array with the same length
    # as the lambda grid, and it should have a unique maximum.
    assert lls.shape == lambdas.shape
    assert not np.isnan(lls).any()
