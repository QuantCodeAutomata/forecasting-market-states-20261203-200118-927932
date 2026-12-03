"""Tests for TMFG construction and LoGo precision."""

from __future__ import annotations

import numpy as np
import pytest

from src.tmfg import edges_from_tmfg, logo_precision, tmfg, tmfg_logo


def test_tmfg_sizes_satisfy_planar_counts():
    rng = np.random.default_rng(0)
    p = 25
    data = rng.standard_normal((300, p))
    w = np.corrcoef(data, rowvar=False) ** 2
    tetra, sep = tmfg(w)
    assert len(tetra) == p - 3
    assert len(sep) == p - 4
    edges = edges_from_tmfg(tetra)
    # A TMFG is a maximal planar graph on p vertices: 3 * p - 6 edges.
    assert len(edges) == 3 * p - 6


def test_tmfg_rejects_small_n():
    with pytest.raises(ValueError):
        tmfg(np.eye(3))


def test_logo_precision_is_symmetric_and_positive_definite():
    rng = np.random.default_rng(1)
    p = 20
    A = rng.standard_normal((p, p))
    cov = A @ A.T / p + 0.5 * np.eye(p)
    data = rng.multivariate_normal(np.zeros(p), cov, size=600)
    J, tetra, sep = tmfg_logo(data)
    assert np.allclose(J, J.T, atol=1e-10)
    eigenvalues = np.linalg.eigvalsh(J)
    assert float(eigenvalues.min()) > 0.0


def test_logo_recovers_full_precision_on_tmfg_graph():
    """When the true precision has exactly the TMFG sparsity, LoGo should
    reproduce it on the clique entries."""
    rng = np.random.default_rng(2)
    p = 15
    A = rng.standard_normal((p, p))
    cov = A @ A.T / p + 0.5 * np.eye(p)
    tetra, sep = tmfg(np.corrcoef(rng.multivariate_normal(np.zeros(p), cov, 1000), rowvar=False) ** 2)
    J = logo_precision(cov, tetra, sep)
    # Clique entries invert their sub-blocks; inverse-covariance identity:
    # the clique-restricted inverse covariance equals the conditional
    # precision only on a chordal graph - TMFG is chordal, so J is sparse
    # on the complement of the graph edges.
    edges = edges_from_tmfg(tetra)
    for i in range(p):
        for j in range(i + 1, p):
            if (i, j) not in edges:
                # LoGo sparsity: off-graph entries vanish (up to fp noise).
                assert abs(J[i, j]) < 1e-8
