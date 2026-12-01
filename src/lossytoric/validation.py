"""Exact check that the random-plaquette gauge model (rpgm.py) reproduces optimal decoding.

Claim being tested (Dennis-Kitaev-Landahl-Preskill 2002): for any history E0 and any cycle
class k,

    P(class k | detection events of E0)  =  Z(J[E0 + l_k]) / sum_k' Z(J[E0 + l_k'])

where l_k is a fixed cycle of class k, J[E] are the plaquette signs that history E induces
(-1 where E has a fault, +1 elsewhere, 0 on erased qubits), and Z(J) is the partition function
of rpgm.py at the Nishimori couplings, built with rpgm.coupling_field and rpgm.plaquettes,
i.e. the production code path.

Left side: ml_bruteforce.class_posteriors (sum over cycles, no gauge model).
Right side: explicit sum over link configurations here.

Normalisation and degeneracy. The map (link configuration U) -> (plaquette values) is
many-to-one: gauge transformations and the 3 holonomies leave all plaquettes unchanged.
If every plaquette pattern is hit equally often (checked explicitly by
plaquette_pattern_multiplicity), that multiplicity is a constant that cancels from the ratio
above, so normalised posteriors can be compared directly. The number of distinct patterns
must also equal the number of boundaries (trivial cycles) on the decoding side, 2^(dim - 3).

Dual map (cube centres are dual sites; dual site (a, b, c) sits at primal (a, b, c) + 1/2).
A fault edge pierces exactly one dual plaquette, the one perpendicular to it:
    x-flip at (x, y, t)    -> plane 2 = (y, t) at dual site (x,     y - 1, t - 1)   timelike
    y-flip at (x, y, t)    -> plane 1 = (x, t) at dual site (x - 1, y,     t - 1)   timelike
    misread at (x, y, t)   -> plane 0 = (x, y) at dual site (x - 1, y - 1, t    )   spacelike
with rpgm.plaquette's convention that the plaquette at s in plane (a, b) has corners s, s + a,
s + b, s + a + b.
"""
from __future__ import annotations

from collections import deque
from typing import Callable

import numpy as np

from . import ml_bruteforce as ml
from .rpgm import coupling_field, nishimori_beta, plaquettes

PLANE_OF_KIND = {"x": (2, (0, -1, -1)), "y": (1, (-1, 0, -1)), "m": (0, (-1, -1, 0))}


def couplings_from_history(bits: np.ndarray, erased: np.ndarray, shape: tuple[int, int, int],
                           zero_erased: bool = True) -> np.ndarray:
    """Plaquette signs J (3, Lx, Ly, T) induced by a history."""
    Lx, Ly, T = shape
    J = np.ones((3, Lx, Ly, T), dtype=np.int8)
    for i, (k, x, y, t) in enumerate(ml.edges(Lx, Ly, T)):
        plane, (dx, dy, dt) = PLANE_OF_KIND[k]
        idx = (plane, (x + dx) % Lx, (y + dy) % Ly, (t + dt) % T)
        J[idx] = 0 if (zero_erased and erased[i]) else 1 - 2 * int(bits[i])
    return J


def class_representatives(shape) -> np.ndarray:
    """reps[k]: a cycle of class k (wx + 2 wy + 4 wt): straight lines through the origin."""
    Lx, Ly, T = shape
    E = ml.edges(Lx, Ly, T)
    line = {
        0: [i for i, (k, x, y, t) in enumerate(E) if k == "x" and y == 0 and t == 0],
        1: [i for i, (k, x, y, t) in enumerate(E) if k == "y" and x == 0 and t == 0],
        2: [i for i, (k, x, y, t) in enumerate(E) if k == "m" and x == 0 and y == 0],
    }
    reps = np.zeros((8, len(E)), dtype=np.uint8)
    for c in range(8):
        for j in range(3):
            if c >> j & 1:
                reps[c, line[j]] ^= 1
    D, H = ml.detection_matrix(*shape), ml.class_matrix(*shape)
    assert not ((D.astype(int) @ reps.T.astype(int)) % 2).any(), "representatives must be cycles"
    assert (ml.label((reps.astype(int) @ H) % 2) == np.arange(8)).all()
    return reps


def spanning_tree_links(shape) -> list[tuple[int, int, int, int]]:
    """Links (mu, x, y, t) of a spanning tree of the periodic dual lattice (BFS from the origin)."""
    seen = {(0, 0, 0)}
    tree, queue = [], deque([(0, 0, 0)])
    while queue:
        s = queue.popleft()
        for mu in range(3):
            for sign in (1, -1):
                nb = list(s)
                nb[mu] = (nb[mu] + sign) % shape[mu]
                nb = tuple(nb)
                if nb in seen:
                    continue
                base = s if sign == 1 else nb                  # link (mu, base) joins base, base + mu
                tree.append((mu, *base))
                seen.add(nb)
                queue.append(nb)
    assert len(tree) == int(np.prod(shape)) - 1
    return tree


def _link_chunks(shape, gauge_fix: bool, chunk: int):
    """Yield link configurations U (n, 3, Lx, Ly, T) covering all 2^n_free assignments."""
    n_links = 3 * int(np.prod(shape))
    fixed = set()
    if gauge_fix:
        fixed = {np.ravel_multi_index(l, (3, *shape)) for l in spanning_tree_links(shape)}
    free = np.array([i for i in range(n_links) if i not in fixed])
    total = 2 ** len(free)
    for start in range(0, total, chunk):
        idx = np.arange(start, min(start + chunk, total), dtype=np.int64)
        bits = (idx[:, None] >> np.arange(len(free))) & 1
        U = np.ones((len(idx), n_links), dtype=np.int8)
        U[:, free] = (1 - 2 * bits).astype(np.int8)
        yield U.reshape(len(idx), 3, *shape)


def plaquette_pattern_multiplicity(shape, gauge_fix: bool, chunk: int = 2 ** 18) -> dict:
    """How many link configurations give each plaquette pattern."""
    codes = []
    for U in _link_chunks(shape, gauge_fix, chunk):
        b = (plaquettes(U).reshape(len(U), -1) < 0).astype(np.int64)
        codes.append(b @ (1 << np.arange(b.shape[1], dtype=np.int64)))
    _, counts = np.unique(np.concatenate(codes), return_counts=True)
    return {"n_patterns": len(counts), "min": int(counts.min()), "max": int(counts.max())}


def production_couplings(J: np.ndarray, p: float, q: float) -> np.ndarray:
    """K as the Monte Carlo builds it: Nishimori betas + rpgm.coupling_field."""
    return coupling_field(J, nishimori_beta(p), nishimori_beta(q), dtype=np.float64)


def gauge_class_posteriors(shape, histories, erased, p, q, gauge_fix=True, chunk=2 ** 18,
                           kfun: Callable = production_couplings, zero_erased=True) -> np.ndarray:
    """Normalised Z(J[E0 + l_k]) over the 8 classes, indexed by the absolute class of E0 + l_k.

    histories, erased: (n, n_edges); p, q: (n,) per-case noise rates.
    kfun(J, p, q) -> K lets the caller substitute a deliberately wrong convention (negative
    controls); zero_erased=False keeps erased plaquettes at +-1 (another wrong convention).
    """
    reps = class_representatives(shape)
    H = ml.class_matrix(*shape)
    n = len(histories)
    Ks, labels = [], []
    for i in range(n):
        for c in range(8):
            Ek = histories[i] ^ reps[c]
            J = couplings_from_history(Ek, erased[i], shape, zero_erased=zero_erased)
            Ks.append(kfun(J, p[i], q[i]).reshape(-1))
            labels.append(int(ml.label((Ek.astype(int) @ H) % 2)))
    Kmat = np.array(Ks).T                                                 # (n_plaq, 8 n)
    logZ = np.full(Kmat.shape[1], -np.inf)
    for U in _link_chunks(shape, gauge_fix, chunk):
        A = plaquettes(U).reshape(len(U), -1).astype(np.float64) @ Kmat   # sum_P K_P U_P
        logZ = np.logaddexp(logZ, np.logaddexp.reduce(A, axis=0))
    out = np.empty((n, 8))
    for i in range(n):
        for c in range(8):
            out[i, labels[8 * i + c]] = logZ[8 * i + c]
    out -= np.logaddexp.reduce(out, axis=1, keepdims=True)
    return np.exp(out)


def make_cases(shape, noise: list[tuple[float, float, float]], per_noise: int, seed: int = 0):
    """Random histories from the noise model, per_noise for each (p, q, e)."""
    rng = np.random.default_rng(seed)
    H, E, P, Q, probs = [], [], [], [], []
    for p, q, e in noise:
        for _ in range(per_noise):
            bits, er = ml.sample_history(*shape, p, q, e, rng)
            H.append(bits), E.append(er), P.append(p), Q.append(q)
            probs.append(ml.fault_probs(*shape, p, q, er))
    return np.array(H), np.array(E), np.array(P), np.array(Q), np.array(probs)
