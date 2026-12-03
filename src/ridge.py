"""Cross-validated Ridge L2 penalised precision matrix.

Precision matrix of the form ``J(lambda) = (S + lambda I)^{-1}``, with
``lambda`` chosen by 5-fold cross-validation of the Gaussian log-likelihood
on the training observations (Section 3 of the paper).
"""

from __future__ import annotations

import numpy as np

from sklearn.model_selection import KFold

DEFAULT_LAMBDAS = np.logspace(-4.0, 1.0, 30)


def _gaussian_ll(X_val: np.ndarray, mean: np.ndarray, J: np.ndarray) -> float:
    """Mean per-observation Gaussian log-likelihood on validation data."""
    p = X_val.shape[1]
    sign, logdet = np.linalg.slogdet(J)
    if sign <= 0:
        return -np.inf
    diff = X_val - mean
    d2 = np.einsum("ti,ij,tj->t", diff, J, diff)
    return float(np.mean(0.5 * (logdet - d2 - p * np.log(2.0 * np.pi))))


def ridge_precision(cov: np.ndarray, lam: float) -> np.ndarray:
    """``J = (S + lam * I)^{-1}``, symmetrized for numerical safety."""
    p = cov.shape[0]
    J = np.linalg.inv(cov + lam * np.eye(p))
    return 0.5 * (J + J.T)


def fit_ridge_precision(
    X_train: np.ndarray,
    *,
    lambdas: np.ndarray | None = None,
    n_folds: int = 5,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit Ridge precision on ``X_train`` with CV over ``lambdas``.

    Returns the precision estimated on the full training set at the best
    lambda, the best lambda, the grid, and the mean CV log-likelihoods.
    """
    lambdas = np.asarray(lambdas if lambdas is not None else DEFAULT_LAMBDAS, dtype=float)
    seed = int(rng.integers(0, 2 ** 31 - 1)) if rng is not None else 0
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    ll = np.zeros(lambdas.size)
    for tr, va in kf.split(X_train):
        X_tr, X_va = X_train[tr], X_train[va]
        mu_tr = X_tr.mean(axis=0)
        cov_tr = np.cov(X_tr, rowvar=False, ddof=1)
        for i, lam in enumerate(lambdas):
            J = ridge_precision(cov_tr, lam)
            ll[i] += _gaussian_ll(X_va, mu_tr, J)
    ll /= n_folds
    best = int(np.argmax(ll))
    cov_full = np.cov(X_train, rowvar=False, ddof=1)
    J_best = ridge_precision(cov_full, float(lambdas[best]))
    return J_best, float(lambdas[best]), lambdas, ll


__all__ = ["fit_ridge_precision", "ridge_precision"]
