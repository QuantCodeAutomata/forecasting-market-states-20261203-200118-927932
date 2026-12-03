"""TMFG and LoGo sparse precision matrix.

Implements the Triangulated Maximally Filtered Graph of Massara et al. 2015
(Network Filtering for Big Data, CoRR abs/1505.02445) and the LoGo sparse
precision matrix construction of Barfuss et al. 2016 (Parsimonious modeling
with information filtering networks).

For ``n`` variables the TMFG produces a planar graph whose clique structure
is a junction tree of ``n - 3`` tetrahedra (4-cliques) joined by ``n - 4``
triangular separators (3-cliques). The LoGo precision matrix is the sum of
the clique precision matrices minus the sum of the separator precision
matrices, each embedded back into the full p x p space.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

Triangle = tuple[int, int, int]
Tetra = tuple[int, int, int, int]


def _triangle(a: int, b: int, c: int) -> Triangle:
    return tuple(sorted((int(a), int(b), int(c))))  # type: ignore[return-value]


def _tetra(a: int, b: int, c: int, d: int) -> Tetra:
    return tuple(sorted((int(a), int(b), int(c), int(d))))  # type: ignore[return-value]


def tmfg(weights: np.ndarray) -> tuple[list[Tetra], list[Triangle]]:
    """Build a TMFG on ``n`` nodes.

    Parameters
    ----------
    weights : (n, n) ndarray
        Symmetric similarity matrix. Standard choice (Barfuss et al. 2016) is
        the squared Pearson correlation of the data.

    Returns
    -------
    tetrahedra : list of 4-tuples
        The ``n - 3`` cliques of the TMFG junction tree.
    separators : list of 3-tuples
        The ``n - 4`` triangular separators, one per vertex added after the
        initial tetrahedron.
    """
    w = np.asarray(weights, dtype=float)
    n = w.shape[0]
    if n < 4:
        raise ValueError("TMFG needs at least 4 variables")
    s = w.copy()
    np.fill_diagonal(s, 0.0)

    # Initial tetrahedron: the 4 vertices with the largest sum of weights.
    sums = s.sum(axis=1)
    initial = np.argsort(-sums)[:4].tolist()
    in_graph = set(initial)
    tetrahedra: list[Tetra] = [_tetra(*initial)]
    separators: list[Triangle] = []
    # Open triangular faces available for insertion.
    faces: list[Triangle] = []
    a, b, c, d = initial
    for tri in ((a, b, c), (a, b, d), (a, c, d), (b, c, d)):
        faces.append(_triangle(*tri))

    # Precompute sum of weights from every candidate vertex to each face.
    # Keep a simple dict of face -> best gain cache invalidated on removal.
    remaining = np.array([v for v in range(n) if v not in in_graph], dtype=int)
    face_arr = np.array([list(f) for f in faces], dtype=int)  # (nF, 3)
    # gains[v, f] = s[v, face_f_0] + s[v, face_f_1] + s[v, face_f_2]
    # for v only in remaining. Maintain full (n_remaining, n_faces) matrix.
    gains = s[np.ix_(remaining, face_arr[:, 0])] \
        + s[np.ix_(remaining, face_arr[:, 1])] \
        + s[np.ix_(remaining, face_arr[:, 2])]

    while remaining.size:
        flat = int(np.argmax(gains))
        vi, fi = divmod(flat, gains.shape[1])
        v_glob = int(remaining[vi])
        face = tuple(int(x) for x in face_arr[fi])  # type: ignore[assignment]
        separators.append(_triangle(*face))
        a, b, c = face
        tetrahedra.append(_tetra(v_glob, a, b, c))
        new_faces = [
            _triangle(v_glob, a, b),
            _triangle(v_glob, a, c),
            _triangle(v_glob, b, c),
        ]
        # Remove row vi (vertex just placed) from remaining & gains.
        remaining = np.delete(remaining, vi)
        gains = np.delete(gains, vi, axis=0)
        # Remove column fi (face just consumed).
        face_arr = np.delete(face_arr, fi, axis=0)
        gains = np.delete(gains, fi, axis=1)
        if remaining.size == 0:
            break
        new_face_arr = np.array([list(f) for f in new_faces], dtype=int)
        face_arr = np.vstack([face_arr, new_face_arr])
        # Gains for the 3 new faces over the remaining vertices.
        new_cols = (
            s[np.ix_(remaining, new_face_arr[:, 0])]
            + s[np.ix_(remaining, new_face_arr[:, 1])]
            + s[np.ix_(remaining, new_face_arr[:, 2])]
        )
        gains = np.hstack([gains, new_cols])
        in_graph.add(v_glob)

    assert len(tetrahedra) == n - 3, (len(tetrahedra), n - 3)
    assert len(separators) == n - 4, (len(separators), n - 4)
    return tetrahedra, separators


def edges_from_tmfg(tetrahedra: Iterable[Tetra]) -> set[tuple[int, int]]:
    """Set of undirected (i, j), i < j, edges of the TMFG."""
    edges: set[tuple[int, int]] = set()
    for t in tetrahedra:
        for i_pos in range(4):
            for j_pos in range(i_pos + 1, 4):
                i, j = t[i_pos], t[j_pos]
                edges.add((min(i, j), max(i, j)))
    return edges


def logo_precision(cov: np.ndarray, tetrahedra: list[Tetra], separators: list[Triangle]) -> np.ndarray:
    """LoGo sparse precision matrix for a given TMFG and sample covariance.

    J_LoGo = sum over 4-cliques of (S_T)^{-1} (zero-extended) minus
             sum over 3-separators of (S_S)^{-1} (zero-extended).
    """
    cov = np.asarray(cov, dtype=float)
    p = cov.shape[0]
    J = np.zeros((p, p), dtype=float)
    for t in tetrahedra:
        idx = list(t)
        sub = cov[np.ix_(idx, idx)]
        inv = np.linalg.inv(sub)
        J[np.ix_(idx, idx)] += inv
    for s in separators:
        idx = list(s)
        sub = cov[np.ix_(idx, idx)]
        inv = np.linalg.inv(sub)
        J[np.ix_(idx, idx)] -= inv
    # Symmetrize to remove floating-point asymmetry.
    J = 0.5 * (J + J.T)
    return J


def tmfg_logo(data: np.ndarray) -> tuple[np.ndarray, list[Tetra], list[Triangle]]:
    """Compute the TMFG-LoGo sparse precision matrix from an (n_samples, p) array."""
    data = np.asarray(data, dtype=float)
    # Pearson correlation; squared values used as TMFG similarity weights
    # following Barfuss et al. 2016.
    corr = np.corrcoef(data, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    weights = corr ** 2
    tetrahedra, separators = tmfg(weights)
    # Sample covariance (Bessel-corrected) for LoGo clique inversions.
    cov = np.cov(data, rowvar=False, ddof=1)
    J = logo_precision(cov, tetrahedra, separators)
    return J, tetrahedra, separators


__all__ = ["tmfg", "logo_precision", "tmfg_logo", "edges_from_tmfg"]
