"""Tests for shared metrics utilities."""

from __future__ import annotations

import numpy as np

from src.metrics import (
    annualized_sharpe,
    avg_segment_length,
    classify_bull_bear,
    common_nnz,
    count_switches,
    log_likelihood_obs,
    nnz_precision,
    segment_lengths,
    segment_lengths_by_cluster,
)


def test_count_switches_on_simple_sequence():
    assert count_switches(np.array([0, 0, 1, 1, 0])) == 2
    assert count_switches(np.array([1])) == 0
    assert count_switches(np.array([])) == 0


def test_segment_lengths_sum_to_length():
    labels = np.array([0, 0, 1, 1, 1, 0, 0])
    segs = segment_lengths(labels)
    assert sum(segs) == labels.size
    assert segs == [2, 3, 2]


def test_segment_lengths_by_cluster():
    labels = np.array([0, 0, 1, 1, 0, 0, 0])
    assert segment_lengths_by_cluster(labels, 0) == [2, 3]
    assert segment_lengths_by_cluster(labels, 1) == [2]


def test_annualized_sharpe_matches_definition():
    rng = np.random.default_rng(0)
    r = rng.normal(0.001, 0.01, size=5000)
    s = annualized_sharpe(r, periods=252)
    expected = (r.mean() / r.std(ddof=1)) * np.sqrt(252)
    assert np.isclose(s, expected)


def test_classify_bull_bear():
    bull, bear = classify_bull_bear(np.array([-0.001, 0.002]))
    assert bull == 1
    assert bear == 0


def test_nnz_and_common_nnz():
    J = np.array([[1.0, 0.1, 0.0], [0.1, 1.0, 0.2], [0.0, 0.2, 1.0]])
    assert nnz_precision(J) == 2
    J2 = np.array([[1.0, 0.0, 0.3], [0.0, 1.0, 0.2], [0.3, 0.2, 1.0]])
    assert common_nnz(J, J2) == 1


def test_log_likelihood_obs_matches_scipy_multivariate_normal():
    from scipy.stats import multivariate_normal

    rng = np.random.default_rng(0)
    p = 5
    A = rng.standard_normal((p, p))
    cov = A @ A.T / p + 0.3 * np.eye(p)
    J = np.linalg.inv(cov)
    mean = rng.standard_normal(p)
    X = rng.multivariate_normal(mean, cov, size=50)
    ll = log_likelihood_obs(X, mean, J)
    ref = multivariate_normal.logpdf(X, mean=mean, cov=cov)
    assert np.allclose(ll, ref, atol=1e-10)


def test_avg_segment_length():
    assert avg_segment_length(np.array([0, 0, 1, 1, 1, 0])) == (2 + 3 + 1) / 3
