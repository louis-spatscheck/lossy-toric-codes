"""Decoding <-> gauge-model correspondence, exactly, on tiny spacetime boxes.

Optimal-decoder posteriors over the 8 cycle classes (brute force over error histories,
ml_bruteforce.py, no gauge-model code) must equal normalised partition functions of the
random-plaquette gauge model with twisted couplings, built through the production code path
(rpgm.coupling_field, rpgm.plaquettes). Includes q != p and erasure, where the plane <-> noise
assignment matters. Negative controls check that the comparison can fail.

The 2x2x2 box runs by default (~10 s). Non-cubic boxes, which break the symmetry between
space and time directions, take a few minutes each: pytest -m slow.
"""
import numpy as np
import pytest

from lossytoric import ml_bruteforce as ml
from lossytoric import validation as v
from lossytoric.rpgm import coupling_field, nishimori_beta

NOISE = [(0.12, 0.12, 0.0), (0.15, 0.05, 0.0), (0.06, 0.20, 0.0), (0.12, 0.08, 0.3), (0.10, 0.10, 0.5)]
ATOL = 1e-9


def _compare(shape, noise, per_noise, seed, **kw):
    H, E, P, Q, probs = v.make_cases(shape, noise, per_noise, seed=seed)
    dec = ml.class_posteriors(*shape, H, probs)
    gau = v.gauge_class_posteriors(shape, H, E, P, Q, **kw)
    return dec, gau


@pytest.mark.parametrize("shape", [(2, 2, 2), (3, 2, 2), (2, 2, 3)])
def test_cycle_space_and_classes(shape):
    """Cycles = histories with no detection events; the class map must hit all 8 classes."""
    n_vertices = int(np.prod(shape))
    info = ml.cycle_space_info(*shape)
    assert info["dim"] == 3 * n_vertices - (n_vertices - 1)   # n_edges - rank(D), D has rank V - 1
    assert info["class_rank"] == 3
    v.class_representatives(shape)                              # asserts: cycles with labels 0..7


@pytest.mark.parametrize("gauge_fix,mult", [(False, 2 ** 7 * 2 ** 3), (True, 2 ** 3)])
def test_plaquette_pattern_multiplicity(gauge_fix, mult):
    """Each plaquette pattern (= each boundary on the decoding side) comes from the same number of
    link configurations: gauge orbit (2^(sites-1)) x holonomies (2^3). This constant cancels in
    the posterior, so normalised Z ratios are the right comparison."""
    shape = (2, 2, 2)
    m = v.plaquette_pattern_multiplicity(shape, gauge_fix=gauge_fix)
    assert m["n_patterns"] == 2 ** (ml.cycle_space_info(*shape)["dim"] - 3)
    assert m["min"] == m["max"] == mult


def test_posteriors_match_2x2x2():
    dec, gau = _compare((2, 2, 2), NOISE, per_noise=4, seed=0)
    assert dec.max(axis=1).min() < 0.99                         # not trivially certain
    np.testing.assert_allclose(gau, dec, atol=ATOL, rtol=0)


def test_full_sum_equals_gauge_fixed_sum():
    dec, gau = _compare((2, 2, 2), NOISE[1:2], per_noise=2, seed=5, gauge_fix=False)
    np.testing.assert_allclose(gau, dec, atol=ATOL, rtol=0)


WRONG = {
    "p and q swapped between planes": dict(kfun=lambda J, p, q: coupling_field(J, nishimori_beta(q), nishimori_beta(p), np.float64)),
    "beta = ln((1-p)/p), missing 1/2": dict(kfun=lambda J, p, q: coupling_field(J, 2 * nishimori_beta(p), 2 * nishimori_beta(q), np.float64)),
    "readout rate ignored": dict(kfun=lambda J, p, q: coupling_field(J, nishimori_beta(p), nishimori_beta(p), np.float64)),
    "erased plaquettes kept at +-1": dict(zero_erased=False),
}


@pytest.mark.parametrize("name", list(WRONG))
def test_wrong_conventions_are_detected(name):
    noise = [(0.15, 0.05, 0.0), (0.06, 0.20, 0.0), (0.12, 0.08, 0.3)]
    dec, gau = _compare((2, 2, 2), noise, per_noise=3, seed=2, **WRONG[name])
    assert np.abs(gau - dec).max() > 1e-3, name


@pytest.mark.slow
@pytest.mark.parametrize("shape", [(3, 2, 2), (2, 2, 3)])
def test_posteriors_match_noncubic(shape):
    dec, gau = _compare(shape, NOISE, per_noise=2, seed=1)
    np.testing.assert_allclose(gau, dec, atol=ATOL, rtol=0)
