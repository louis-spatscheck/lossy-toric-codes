"""Exact maximum-likelihood decoding by brute force on a tiny spacetime lattice.

Reference for validating the gauge-model mapping (see validation.py). This module is
deliberately independent of rpgm.py: it knows nothing about plaquettes, gauge fields,
couplings or duality. It only knows the noise model and how detection events arise.

Noise model (phenomenological, one sector)
------------------------------------------
Toric code on an Lx x Ly torus, X errors only, checks on vertices. T rounds of syndrome
measurement. In round t:
  * each qubit flips with probability p, or is erased (heralded, replaced by a maximally
    mixed qubit, i.e. an X error with probability 1/2 at a known location) with probability e;
  * each check outcome is misread with probability q.
A history is the list of fault locations ("edges"):
  ('x', x, y, t): qubit on the edge (x, y)-(x+1, y) flipped in round t
  ('y', x, y, t): qubit on the edge (x, y)-(x, y+1) flipped in round t
  ('m', x, y, t): check at vertex (x, y) misread in round t
Detection events (what a decoder sees) are changes of the measured syndrome between rounds:
  d(v, t) = s_t(v) + s_{t-1}(v)  with  s_t = (boundary of all flips up to t) + m_t,
so d(v, t) = (boundary of round-t flips)(v) + m_t(v) + m_{t-1}(v)   (mod 2).
Time is taken periodic (t - 1 at t = 0 means T - 1), the same boundary condition as the
production Monte Carlo; a real memory experiment has open time boundaries instead.

Two histories with the same detection events differ by a cycle (a history with no
detection events). The posterior over the 8 cycle classes (wx, wy, wt) is what the
optimal decoder computes; (wx, wy) are the logical errors, wt is a closed loop of
readout errors in time and carries no logical information.
"""
from __future__ import annotations

import numpy as np

KINDS = ("x", "y", "m")


def edges(Lx: int, Ly: int, T: int) -> list[tuple[str, int, int, int]]:
    """All fault locations in a fixed order: x-flips, y-flips, misreads."""
    return [(k, x, y, t) for k in KINDS for x in range(Lx) for y in range(Ly) for t in range(T)]


def detection_matrix(Lx: int, Ly: int, T: int) -> np.ndarray:
    """D[v, i] = 1 if fault i toggles detection event v = (x, y, t) (flattened). Built from the
    physical rule above, one fault at a time."""
    E = edges(Lx, Ly, T)
    D = np.zeros((Lx * Ly * T, len(E)), dtype=np.uint8)
    v = lambda x, y, t: np.ravel_multi_index((x % Lx, y % Ly, t % T), (Lx, Ly, T))
    for i, (k, x, y, t) in enumerate(E):
        if k == "x":                       # flips the checks at both ends of the edge, in round t
            hits = [v(x, y, t), v(x + 1, y, t)]
        elif k == "y":
            hits = [v(x, y, t), v(x, y + 1, t)]
        else:                              # misread in round t: changes d at t and at t + 1
            hits = [v(x, y, t), v(x, y, t + 1)]
        for h in hits:
            D[h, i] ^= 1
    return D


def class_matrix(Lx: int, Ly: int, T: int) -> np.ndarray:
    """H[i, j]: fault i contributes to winding j = (wx, wy, wt). A cycle winds in x iff it crosses
    the plane x = 1/2 an odd number of times, i.e. contains an odd number of x-flips at x = 0;
    likewise y-flips at y = 0, and misreads in round 0 for time."""
    E = edges(Lx, Ly, T)
    H = np.zeros((len(E), 3), dtype=np.uint8)
    for i, (k, x, y, t) in enumerate(E):
        H[i, 0] = k == "x" and x == 0
        H[i, 1] = k == "y" and y == 0
        H[i, 2] = k == "m" and t == 0
    return H


def label(bits: np.ndarray) -> np.ndarray:
    """(wx, wy, wt) -> wx + 2 wy + 4 wt."""
    return bits[..., 0] + 2 * bits[..., 1] + 4 * bits[..., 2]


def gf2_nullspace(A: np.ndarray) -> np.ndarray:
    """Basis (rows) of {c : A c = 0 mod 2}."""
    A = A.copy() % 2
    m, n = A.shape
    pivots, r = [], 0
    for c in range(n):
        rows = np.nonzero(A[r:, c])[0]
        if len(rows) == 0:
            continue
        p = r + rows[0]
        A[[r, p]] = A[[p, r]]
        for i in range(m):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        pivots.append(c)
        r += 1
        if r == m:
            break
    free = [c for c in range(n) if c not in pivots]
    basis = np.zeros((len(free), n), dtype=np.uint8)
    for j, f in enumerate(free):
        basis[j, f] = 1
        for i, pc in enumerate(pivots):
            basis[j, pc] = A[i, f]
    return basis


def fault_probs(Lx: int, Ly: int, T: int, p: float, q: float, erased: np.ndarray | None = None) -> np.ndarray:
    """Per-fault flip probability: p for qubits, q for readouts, 1/2 for erased qubits.
    erased: boolean mask over edges (only qubit faults may be erased)."""
    E = edges(Lx, Ly, T)
    pr = np.array([q if k == "m" else p for k, *_ in E], dtype=float)
    if erased is not None:
        assert not any(erased[i] and E[i][0] == "m" for i in range(len(E)))
        pr[erased] = 0.5
    return pr


def sample_history(Lx, Ly, T, p, q, e, rng):
    """One random history from the noise model: (fault bits, erased mask)."""
    E = edges(Lx, Ly, T)
    is_qubit = np.array([k != "m" for k, *_ in E])
    erased = is_qubit & (rng.random(len(E)) < e)
    pr = fault_probs(Lx, Ly, T, p, q, erased)
    return (rng.random(len(E)) < pr).astype(np.uint8), erased


def class_posteriors(Lx: int, Ly: int, T: int, histories: np.ndarray, probs: np.ndarray,
                     chunk_bits: int = 17) -> np.ndarray:
    """Exact P(class | detection events) for each history, by summing over all cycles.

    histories: (n, n_edges) fault bits E0; probs: (n, n_edges) flip probabilities.
    Returns (n, 8): entry [i, k] = P(the true history lies in E0_i + (cycles of class k') | d)
    with k = label of the full history E0_i + c, i.e. classes are absolute, not relative to E0.
    """
    D = detection_matrix(Lx, Ly, T)
    H = class_matrix(Lx, Ly, T)
    B = gf2_nullspace(D)                                   # basis of all cycles
    k = len(B)
    histories = np.atleast_2d(histories).astype(np.uint8)
    probs = np.atleast_2d(probs).astype(float)
    n = len(histories)
    # log Pr(E0 + c) = sum_e [b ln p + (1-b) ln(1-p)],  b = E0 xor c  ->  base + c . s
    lp, lq = np.log(probs), np.log1p(-probs)
    base = (histories * lp + (1 - histories) * lq).sum(axis=1)           # (n,)
    s = ((1 - 2 * histories.astype(float)) * (lp - lq)).T                # (n_edges, n)
    h0 = label((histories.astype(int) @ H) % 2)                          # (n,)

    lo = min(k, chunk_bits)
    low = np.zeros((1, B.shape[1]), dtype=np.uint8)
    for j in range(lo):                                                  # all combos of first lo
        low = np.concatenate([low, low ^ B[j]])
    low_cls = label((low.astype(int) @ H) % 2)
    acc = np.full((n, 8), -np.inf)
    for hi in range(2 ** (k - lo)):
        hv = np.zeros(B.shape[1], dtype=np.uint8)
        for j in range(k - lo):
            if hi >> j & 1:
                hv ^= B[lo + j]
        C = low ^ hv
        lw = C.astype(float) @ s                                         # (2^lo, n)
        cls = low_cls ^ label((hv.astype(int) @ H) % 2)
        for c in range(8):
            m = cls == c
            if m.any():
                acc[:, c] = np.logaddexp(acc[:, c], np.logaddexp.reduce(lw[m], axis=0))
    acc += base[:, None]
    # absolute class of E0 + c is h0 xor class(c)
    out = np.empty_like(acc)
    for i in range(n):
        for c in range(8):
            out[i, h0[i] ^ c] = acc[i, c]
    out -= np.logaddexp.reduce(out, axis=1, keepdims=True)
    return np.exp(out)


def gf2_rank(A: np.ndarray) -> int:
    return A.shape[1] - len(gf2_nullspace(A))


def cycle_space_info(Lx: int, Ly: int, T: int) -> dict:
    """Dimension of the cycle space, and the rank of the class map on it. Rank 3 means every
    one of the 8 classes is reached and (the map being linear) all classes are equally large;
    boundaries (trivial cycles) then form a subspace of dimension dim - 3."""
    D = detection_matrix(Lx, Ly, T)
    H = class_matrix(Lx, Ly, T)
    B = gf2_nullspace(D)
    assert not ((D.astype(int) @ B.T.astype(int)) % 2).any()
    return {"dim": len(B), "class_rank": gf2_rank(((B.astype(int) @ H) % 2).T.astype(np.uint8))}
