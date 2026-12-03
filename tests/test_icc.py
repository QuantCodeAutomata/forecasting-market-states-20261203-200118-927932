"""Tests for the ICC clustering on synthetic two-regime data."""

from __future__ import annotations

import numpy as np

from src.icc import icc_cluster
from src.metrics import classify_bull_bear, sharpe_per_stock


def _agreement(pred: np.ndarray, truth: np.ndarray) -> float:
    acc = float(np.mean(pred == truth))
    return max(acc, 1.0 - acc)


def test_icc_sparse_recovers_regimes(toy_two_regime_returns):
    df, truth = toy_two_regime_returns
    rng = np.random.default_rng(10)
    result = icc_cluster(df.values, K=2, gamma=16.0, method="sparse", rng=rng)
    assert result.labels.shape == (df.shape[0],)
    assert _agreement(result.labels, truth) > 0.80


def test_icc_full_also_recovers_regimes(toy_two_regime_returns):
    df, truth = toy_two_regime_returns
    rng = np.random.default_rng(11)
    result = icc_cluster(df.values, K=2, gamma=14.7, method="full", rng=rng)
    assert _agreement(result.labels, truth) > 0.80


def test_icc_zero_gamma_runs(toy_two_regime_returns):
    df, truth = toy_two_regime_returns
    rng = np.random.default_rng(12)
    result = icc_cluster(df.values, K=2, gamma=0.0, method="sparse", rng=rng)
    assert result.labels.shape == (df.shape[0],)


def test_bull_cluster_has_higher_mean_returns(toy_two_regime_returns):
    df, _ = toy_two_regime_returns
    rng = np.random.default_rng(13)
    result = icc_cluster(df.values, K=2, gamma=16.0, method="sparse", rng=rng)
    means = [df.values[result.labels == k].mean() for k in range(2)]
    bull, bear = classify_bull_bear(np.asarray(means))
    assert means[bull] > means[bear]
    sr_bull = sharpe_per_stock(df.values, result.labels, bull)
    sr_bear = sharpe_per_stock(df.values, result.labels, bear)
    # Most names should have the right-sign Sharpe ratio per regime.
    assert np.nanmean(sr_bull > 0) > 0.75
    assert np.nanmean(sr_bear < 0) > 0.75
