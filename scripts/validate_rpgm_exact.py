"""Exact validation of the decoding -> random-plaquette gauge model mapping (milestone M1).

For random error histories on tiny periodic spacetime boxes, compares
  * the optimal decoder's posterior over the 8 cycle classes, by brute force over histories
    (lossytoric.ml_bruteforce: no gauge-model code), with
  * normalised partition functions Z(J[E0 + l_k]) of the gauge model, by exact enumeration of
    link configurations through the production code path (rpgm.coupling_field, rpgm.plaquettes).
Covers q != p and erasure. Also runs negative controls (deliberately wrong conventions), which
must disagree, and checks that every plaquette pattern has the same multiplicity.

python scripts/validate_rpgm_exact.py            # 2x2x2, 3x2x2 (L_x = 3), 2x2x3 (T = 3): ~10 min
python scripts/validate_rpgm_exact.py --quick    # 2x2x2 only: ~30 s
Writes results/rpgm_exact_validation.csv.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from lossytoric import ml_bruteforce as ml
from lossytoric import validation as v
from lossytoric.rpgm import coupling_field, nishimori_beta as nb

ROOT = Path(__file__).resolve().parents[1]
NOISE = [(0.12, 0.12, 0.0), (0.15, 0.05, 0.0), (0.06, 0.20, 0.0), (0.12, 0.08, 0.3), (0.10, 0.10, 0.5)]
CONTROLS = {
    "production convention": dict(),
    "CONTROL: p and q swapped between planes": dict(kfun=lambda J, p, q: coupling_field(J, nb(q), nb(p), np.float64)),
    "CONTROL: beta = ln((1-p)/p), no 1/2": dict(kfun=lambda J, p, q: coupling_field(J, 2 * nb(p), 2 * nb(q), np.float64)),
    "CONTROL: readout rate ignored": dict(kfun=lambda J, p, q: coupling_field(J, nb(p), nb(p), np.float64)),
    "CONTROL: erased plaquettes kept at +-1": dict(zero_erased=False),
}
TOL = 1e-9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--per-noise", type=int, default=3, help="random histories per (p, q, e)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    shapes = [(2, 2, 2)] if a.quick else [(2, 2, 2), (3, 2, 2), (2, 2, 3)]
    rows, ok = [], True
    for shape in shapes:
        t0 = time.time()
        info = ml.cycle_space_info(*shape)
        mult = v.plaquette_pattern_multiplicity(shape, gauge_fix=True)
        mult_ok = mult["min"] == mult["max"] and mult["n_patterns"] == 2 ** (info["dim"] - 3)
        ok &= mult_ok and info["class_rank"] == 3
        print(f"\nbox Lx x Ly x T = {shape}: cycle space dim {info['dim']}, class rank {info['class_rank']}; "
              f"{mult['n_patterns']} plaquette patterns (= 2^{info['dim'] - 3} boundaries), "
              f"each from {mult['min']}..{mult['max']} gauge-fixed configurations -> "
              f"{'OK' if mult_ok else 'FAIL'}")
        H, E, P, Q, probs = v.make_cases(shape, NOISE, a.per_noise, seed=a.seed)
        dec = ml.class_posteriors(*shape, H, probs)
        print(f"  {len(H)} histories over (p, q, e) = {NOISE}; largest class posterior per history "
              f"ranges {dec.max(1).min():.3f}..{dec.max(1).max():.3f}")
        for name, kw in CONTROLS.items():
            gau = v.gauge_class_posteriors(shape, H, E, P, Q, **kw)
            d = np.abs(gau - dec)
            per_noise = d.max(axis=1).reshape(len(NOISE), a.per_noise).max(axis=1)
            control = name.startswith("CONTROL")
            passed = (d.max() > 1e-3) if control else (d.max() < TOL)
            ok &= passed
            verdict = ("detected" if passed else "NOT DETECTED") if control else ("agree" if passed else "DISAGREE")
            print(f"  {name:42s} max |dP| = {d.max():.1e}  -> {verdict}")
            for (p, q, e), x in zip(NOISE, per_noise):
                rows.append([*shape, name, p, q, e, f"{x:.3e}"])
        print(f"  ({time.time() - t0:.0f} s)")
    out = ROOT / "results" / "rpgm_exact_validation.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Lx", "Ly", "T", "convention", "p", "q", "e", "max_abs_posterior_diff"])
        w.writerows(rows)
    print(f"\n{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'}; table in {out.relative_to(ROOT)}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
