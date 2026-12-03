"""Evaluation metrics used by the paper experiments."""

from __future__ import annotations

import numpy as np

TRADING_DAYS = 252  # annualization base for Sharpe ratio (paper does not state it)


def annualized_sharpe(returns: np.ndarray, periods: int = TRADING_DAYS) -> float:
    """Annualized Sharpe ratio: mean / std * sqrt(periods)."""
    r = np.asarray(returns, dtype=float)
    if r.size < 2:
        return float("nan")
    sd = float(np.std(r, ddof=1))
    if sd == 0.0:
        return float("nan")
    return float(np.mean(r) / sd * np.sqrt(periods))


def sharpe_per_stock(returns: np.ndarray, labels: np.ndarray, cluster: int) -> np.ndarray:
    """Annualized Sharpe ratio per stock restricted to days in ``cluster``."""
    rets = np.asarray(returns, dtype=float)
    mask = np.asarray(labels) == cluster
    out = np.full(rets.shape[1], np.nan)
    if int(mask.sum()) < 2:
        return out
    sub = rets[mask]
    sd = np.std(sub, axis=0, ddof=1)
    mu = np.mean(sub, axis=0)
    good = sd > 0.0
    out[good] = mu[good] / sd[good] * np.sqrt(TRADING_DAYS)
    return out


def count_switches(labels: np.ndarray) -> int:
    """Number of cluster transitions (adjacent differences) in ``labels``."""
    lab = np.asarray(labels)
    if lab.size < 2:
        return 0
    return int(np.sum(np.diff(lab) != 0))


def segment_lengths(labels: np.ndarray) -> list[int]:
    """Lengths of contiguous runs of the same cluster label."""
    lab = np.asarray(labels)
    if lab.size == 0:
        return []
    boundaries = np.where(np.diff(lab) != 0)[0] + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [lab.size]))
    return [int(e - s) for s, e in zip(starts, ends)]


def segment_lengths_by_cluster(labels: np.ndarray, cluster: int) -> list[int]:
    """Lengths of contiguous runs equal to ``cluster``."""
    lab = np.asarray(labels)
    if lab.size == 0:
        return []
    out: list[int] = []
    boundaries = np.where(np.diff(lab) != 0)[0] + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [lab.size]))
    for s, e in zip(starts, ends):
        if lab[s] == cluster:
            out.append(int(e - s))
    return out


def avg_segment_length(labels: np.ndarray) -> float:
    """Average length of a contiguous cluster segment."""
    segs = segment_lengths(labels)
    if not segs:
        return 0.0
    return float(np.mean(segs))


def nnz_precision(J: np.ndarray, tol: float = 1e-12) -> int:
    """Count off-diagonal non-zero entries in a symmetric precision matrix.

    Entries ``|J_ij|`` strictly above ``tol`` for ``i < j``.
    """
    p = J.shape[0]
    mask = np.triu(np.ones((p, p), dtype=bool), k=1)
    return int(np.sum(np.abs(J[mask]) > tol))


def common_nnz(J1: np.ndarray, J2: np.ndarray, tol: float = 1e-12) -> int:
    """Off-diagonal non-zero entries that are non-zero in both ``J1`` and ``J2``."""
    p = J1.shape[0]
    mask = np.triu(np.ones((p, p), dtype=bool), k=1)
    return int(np.sum((np.abs(J1[mask]) > tol) & (np.abs(J2[mask]) > tol)))


def classify_bull_bear(mean_ret_per_cluster: np.ndarray) -> tuple[int, int]:
    """Cluster indices (bull, bear) based on highest and lowest mean return."""
    order = np.argsort(mean_ret_per_cluster)
    bear = int(order[0])
    bull = int(order[-1])
    return bull, bear


def log_likelihood_obs(X: np.ndarray, mean: np.ndarray, J: np.ndarray) -> np.ndarray:
    """Observation-wise multivariate-normal log-likelihood (paper Section 3).

    ``L_s = 1/2 (log|J| - d_s^2 - p log(2 pi))``
    """
    p = X.shape[1]
    sign, logdet = np.linalg.slogdet(J)
    if sign <= 0:
        raise ValueError("precision matrix is not positive definite")
    diff = X - mean
    d2 = np.einsum("ti,ij,tj->t", diff, J, diff)
    return 0.5 * (logdet - d2 - p * np.log(2.0 * np.pi))


__all__ = [
    "annualized_sharpe",
    "sharpe_per_stock",
    "count_switches",
    "segment_lengths",
    "segment_lengths_by_cluster",
    "avg_segment_length",
    "nnz_precision",
    "common_nnz",
    "classify_bull_bear",
    "log_likelihood_obs",
    "TRADING_DAYS",
]
