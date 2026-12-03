"""Tests for the Viterbi temporal regularisation."""

from __future__ import annotations

import numpy as np

from src.icc import viterbi_assign


def test_viterbi_gamma_zero_matches_argmin():
    rng = np.random.default_rng(3)
    d = rng.random((50, 2))
    labels = viterbi_assign(d, gamma=0.0)
    assert np.array_equal(labels, np.argmin(d, axis=1))


def test_viterbi_large_gamma_forces_single_state():
    d = np.column_stack([np.zeros(30), np.full(30, 0.1)])
    # perturb two entries so argmin flips without the penalty
    d[10, 0] = 1.0
    d[20, 0] = 1.0
    labels = viterbi_assign(d, gamma=1000.0)
    # With a huge penalty, once we start in a state we must stay in it.
    assert len(np.unique(np.diff(labels))) == 1 or np.all(np.diff(labels) == 0)


def test_viterbi_reduces_switch_count():
    rng = np.random.default_rng(4)
    T = 200
    d = rng.random((T, 2)) * 0.5
    labels_no_pen = viterbi_assign(d, gamma=0.0)
    labels_pen = viterbi_assign(d, gamma=1.0)
    n0 = int(np.sum(np.diff(labels_no_pen) != 0))
    n1 = int(np.sum(np.diff(labels_pen) != 0))
    assert n1 <= n0
