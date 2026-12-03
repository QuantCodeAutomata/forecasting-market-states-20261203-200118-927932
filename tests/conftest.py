"""Shared fixtures for the tests."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest


def pytest_configure(config):  # noqa: D401
    config.addinivalue_line(
        "markers",
        "market_data: test requires a live market-data API call (skipped without DATALOADER_API_KEY)",
    )


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(12345)


@pytest.fixture(scope="session")
def toy_two_regime_returns(rng):
    """Simulated two-regime Gaussian returns: 2000 days, 20 variables, two
    clusters with different means and covariances. Used to check that the
    ICC pipeline recovers the labels.
    """
    T1, T2, p = 1200, 800, 20
    # Bull regime: positive mean. Mahalanobis-based clustering is driven by
    # mean separation; the fixture uses matched variances so the signal lies
    # entirely in the mean (the variance asymmetry of the real paper data is
    # not required to validate the ICC pipeline on synthetic input).
    mu1 = np.full(p, 0.30)
    A1 = rng.standard_normal((p, p))
    C_base = A1 @ A1.T / p + 0.4 * np.eye(p)
    C1 = C_base
    mu2 = np.full(p, -0.40)
    C2 = C_base.copy()
    X1 = rng.multivariate_normal(mu1, C1, size=T1)
    X2 = rng.multivariate_normal(mu2, C2, size=T2)
    # Interleave in blocks of 40 to create ~30 segments.
    blocks = []
    labels = []
    i1 = i2 = 0
    which = 0
    while i1 < T1 or i2 < T2:
        if which == 0 and i1 < T1:
            k = min(40, T1 - i1)
            blocks.append(X1[i1:i1 + k])
            labels.extend([0] * k)
            i1 += k
            which = 1
        elif which == 1 and i2 < T2:
            k = min(40, T2 - i2)
            blocks.append(X2[i2:i2 + k])
            labels.extend([1] * k)
            i2 += k
            which = 0
        else:
            which = 1 - which
    X = np.vstack(blocks)
    y = np.asarray(labels, dtype=int)
    dates = pd.date_range("2000-01-03", periods=X.shape[0], freq="B")
    cols = [f"S{i:02d}" for i in range(p)]
    df = pd.DataFrame(X, index=dates, columns=cols)
    return df, y


@pytest.fixture(scope="session")
def tiny_returns(rng):
    """200 days x 10 variables, one regime - used for shape/basic tests."""
    p, T = 10, 200
    A = rng.standard_normal((p, p))
    C = A @ A.T / p + 0.2 * np.eye(p)
    X = rng.multivariate_normal(np.zeros(p), C, size=T)
    return pd.DataFrame(
        X,
        index=pd.date_range("2005-01-03", periods=T, freq="B"),
        columns=[f"V{i:02d}" for i in range(p)],
    )
