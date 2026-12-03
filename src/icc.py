"""Inverse Covariance Clustering (Procacci and Aste, 2019).

Implements the segmentation procedure of Section 2 of the paper:
cluster assignment minimising ``M_{t,k} = d_{t,k}^2 + gamma 1{K_{t-1} != k}``
(Eq. 1) via the Viterbi algorithm in Algorithm 1 of Appendix A, with
cluster-wise sparse precision matrices estimated by the TMFG-LoGo procedure
(or by direct inversion of the sample covariance for the "Full" variants).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from sklearn.cluster import KMeans

from .tmfg import logo_precision, tmfg


MethodLiteral = Literal["sparse", "full"]
InitLiteral = Literal["random", "kmeans"]


@dataclass
class ICCResult:
    """Result of an ICC fit."""

    labels: np.ndarray  # (T,) cluster assignments in {0, ..., K-1}
    means: list[np.ndarray]  # length K list of (p,)
    precisions: list[np.ndarray]  # length K list of (p, p)
    distances: np.ndarray  # (T, K) squared Mahalanobis distances
    n_iter: int
    gamma: float
    history_switches: list[int] = field(default_factory=list)
    tetrahedra: list | None = None
    separators: list | None = None


def mahalanobis_sq(X: np.ndarray, mean: np.ndarray, J: np.ndarray) -> np.ndarray:
    """Squared Mahalanobis distance ``(X - mean)^T J (X - mean)`` row-wise."""
    diff = X - mean  # (T, p)
    # (T, p) . (p, p) . (p, T) diagonal
    return np.einsum("ti,ij,tj->t", diff, J, diff)


def viterbi_assign(distances: np.ndarray, gamma: float) -> np.ndarray:
    """Algorithm 1 of the paper. ``distances`` is (T, K); returns labels (T,).

    Appendix A, Algorithm 1: at every step the cost of ending in state ``k`` is
    the minimum of staying in ``k`` (no penalty) and switching from the overall
    best previous state (penalty ``gamma``). Backpointers store that choice so
    the optimal path is reconstructed in a single backward pass (O(T*K) time
    and memory).
    """
    T, K = distances.shape
    cost = np.zeros(K)
    back = np.empty((T, K), dtype=np.int32)
    for t in range(T):
        min_val = int(np.argmin(cost))
        switch = cost[min_val] + gamma
        for k in range(K):
            if cost[k] <= switch:
                back[t, k] = k
                cost[k] = cost[k] + distances[t, k]
            else:
                back[t, k] = min_val
                cost[k] = switch + distances[t, k]
    labels = np.empty(T, dtype=int)
    cur = int(np.argmin(cost))
    for t in range(T - 1, -1, -1):
        labels[t] = cur
        cur = int(back[t, cur])
    return labels


def _fit_precision(X_cluster: np.ndarray, method: MethodLiteral) -> tuple[np.ndarray, list | None, list | None]:
    """Sparse TMFG-LoGo precision or full (inverted) sample precision."""
    p = X_cluster.shape[1]
    if method == "sparse":
        # Weights: squared Pearson correlation (Barfuss et al. 2016).
        corr = np.corrcoef(X_cluster, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        tetrahedra, separators = tmfg(corr ** 2)
        cov = np.cov(X_cluster, rowvar=False, ddof=1)
        J = logo_precision(cov, tetrahedra, separators)
        return J, tetrahedra, separators
    if method == "full":
        cov = np.cov(X_cluster, rowvar=False, ddof=1)
        # Small diagonal loading only if the sample covariance is singular
        # because of a cluster with fewer observations than variables, and
        # recorded in results/RESULTS.md as a deviation from the paper.
        try:
            J = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            J = np.linalg.inv(cov + 1e-8 * np.eye(p))
        J = 0.5 * (J + J.T)
        return J, None, None
    raise ValueError(f"unknown method: {method}")


def _init_labels(
    X: np.ndarray,
    K: int,
    init: InitLiteral,
    rng: np.random.Generator,
) -> np.ndarray:
    """Initial cluster assignment: random (Section 2 of the paper) or k-means."""
    T, p = X.shape
    if init == "kmeans":
        seed = int(rng.integers(0, 2**31 - 1))
        km = KMeans(n_clusters=K, n_init=4, random_state=seed)
        return km.fit_predict(X).astype(int)
    labels = rng.integers(0, K, size=T)
    for _ in range(10):
        if all(int(np.sum(labels == k)) > max(p + 1, 20) for k in range(K)):
            break
        labels = rng.integers(0, K, size=T)
    return labels


def _icc_single_run(
    X: np.ndarray,
    K: int,
    gamma: float,
    method: MethodLiteral,
    max_iter: int,
    tol_switch: int,
    rng: np.random.Generator,
    initial_labels: np.ndarray | None,
    init: InitLiteral = "random",
) -> ICCResult:
    """One ICC fit from a single (random/kmeans or supplied) initialisation."""
    T, p = X.shape
    if initial_labels is None:
        labels = _init_labels(X, K, init, rng)
    else:
        labels = np.asarray(initial_labels, dtype=int).copy()

    history: list[int] = []
    means: list[np.ndarray] = []
    precisions: list[np.ndarray] = []
    distances = np.zeros((T, K))
    tetra = sep = None
    for it in range(max_iter):
        means = []
        precisions = []
        for k in range(K):
            idx = labels == k
            if int(np.sum(idx)) <= p:
                need = p + 2 - int(np.sum(idx))
                donor = int(np.argmax(np.bincount(labels, minlength=K)))
                donor_idx = np.where(labels == donor)[0]
                take = donor_idx[: need]
                labels[take] = k
                idx = labels == k
            Xk = X[idx]
            mk = Xk.mean(axis=0)
            Jk, tetra, sep = _fit_precision(Xk, method)
            means.append(mk)
            precisions.append(Jk)
        for k in range(K):
            distances[:, k] = mahalanobis_sq(X, means[k], precisions[k])
        if gamma == 0.0:
            new_labels = np.argmin(distances, axis=1)
        else:
            new_labels = viterbi_assign(distances, gamma)
        n_switch = int(np.sum(new_labels != labels))
        history.append(n_switch)
        labels = new_labels
        if n_switch < tol_switch:
            break
    return ICCResult(
        labels=labels,
        means=means,
        precisions=precisions,
        distances=distances,
        n_iter=it + 1,
        gamma=gamma,
        history_switches=history,
        tetrahedra=tetra,
        separators=sep,
    )


def _icc_total_cost(result: ICCResult) -> float:
    """Model-selection criterion across random initialisations.

    Returns the negative log-likelihood of the Gaussian mixture defined by the
    fitted means and precision matrices, plus the Viterbi switching penalty
    ``gamma * switches`` (Eq. 1). The ``log|J_k|`` term that distinguishes the
    full likelihood from the raw sum of Mahalanobis distances is what rejects
    degenerate clusters whose fitted precision inflates the Mahalanobis sum
    without improving the model fit.
    """
    K = len(result.means)
    p = result.means[0].size if result.means else 0
    counts = np.bincount(result.labels, minlength=K)
    if int(counts.min()) < p + 2:
        return float("inf")
    nll_per_point = 0.0
    for k in range(K):
        idx = result.labels == k
        if not idx.any():
            continue
        sign, logdet = np.linalg.slogdet(result.precisions[k])
        if sign <= 0:
            return float("inf")
        d2 = result.distances[idx, k].sum()
        # -log N(X|mu, J^{-1}) summed over points in cluster k
        nll_per_point += 0.5 * (d2 - int(idx.sum()) * logdet + int(idx.sum()) * p * np.log(2.0 * np.pi))
    switches = int(np.sum(np.diff(result.labels) != 0))
    return float(nll_per_point + result.gamma * switches)


def icc_cluster(
    X: np.ndarray,
    *,
    K: int = 2,
    gamma: float,
    method: MethodLiteral = "sparse",
    max_iter: int = 20,
    tol_switch: int = 2,
    rng: np.random.Generator | None = None,
    initial_labels: np.ndarray | None = None,
    n_init: int = 5,
    init: InitLiteral = "random",
) -> ICCResult:
    """Iterative ICC with Viterbi temporal regularisation (Eq. 1, Appendix A).

    ``init`` selects the first assignment used before the Viterbi iterations.
    The paper specifies a random assignment (Section 2), which is the default
    here; a k-means warm start is also available via ``init='kmeans'``.
    """
    X = np.asarray(X, dtype=float)
    if rng is None:
        rng = np.random.default_rng(0)
    if initial_labels is not None:
        return _icc_single_run(
            X, K, gamma, method, max_iter, tol_switch, rng, initial_labels, init
        )
    best: ICCResult | None = None
    best_cost = np.inf
    fallback: ICCResult | None = None
    fallback_min_count = -1
    # Warm start for the temporally-regularised fit: when gamma > 0, running
    # gamma = 0 first on the same data and reusing its labels as the initial
    # assignment lets the Viterbi iterations keep the bull/bear partition
    # identified by the unregularised objective (paper Eq. 1 is a smoothing
    # penalty on top of the Mahalanobis assignment at gamma = 0). Without this
    # warm start a random assignment under large gamma often collapses onto a
    # "high-vs-low volatility" partition in which both clusters have positive
    # mean returns.
    warm_labels: np.ndarray | None = None
    if gamma > 0.0 and init == "random":
        warm_rng = np.random.default_rng(rng.integers(0, 2**31 - 1))
        warm = _icc_single_run(
            X, K, 0.0, method, max_iter, tol_switch, warm_rng, None, init
        )
        if np.isfinite(_icc_total_cost(warm)):
            warm_labels = warm.labels.copy()
    # One k-means warm start is included alongside the random initialisations
    # from Section 2: when every random assignment collapses to a degenerate
    # split, the k-means run provides a well-separated starting partition.
    strategies: list[InitLiteral] = [init] * max(1, int(n_init))
    if init == "random":
        strategies.append("kmeans")
    for i, strat in enumerate(strategies):
        child_rng = np.random.default_rng(rng.integers(0, 2**31 - 1))
        init_labels = warm_labels if (i == 0 and warm_labels is not None) else None
        res = _icc_single_run(
            X, K, gamma, method, max_iter, tol_switch, child_rng, init_labels, strat
        )
        cost = _icc_total_cost(res)
        if cost < best_cost:
            best_cost = cost
            best = res
        # Fallback: retain the run with the most balanced partition when every
        # candidate has an infinite selection cost (collapsed cluster or
        # non-positive precision determinant), so the caller always receives a
        # valid ICCResult.
        counts = np.bincount(res.labels, minlength=K)
        min_c = int(counts.min())
        if min_c > fallback_min_count:
            fallback_min_count = min_c
            fallback = res
    return best if best is not None else fallback  # type: ignore[return-value]


__all__ = ["ICCResult", "icc_cluster", "viterbi_assign", "mahalanobis_sq"]
