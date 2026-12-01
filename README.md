# lossy-toric-codes

[![tests](https://github.com/louis-spatscheck/lossy-toric-codes/actions/workflows/tests.yml/badge.svg)](https://github.com/louis-spatscheck/lossy-toric-codes/actions/workflows/tests.yml)

This is an independently initiated research project, developed alongside my master's research on SADflow.jl .
This project computes error-correction thresholds of the toric code under combined bit-flip and
erasure noise. How much heralded loss can the code tolerate, and how close does a practical decoder
come to optimal decoding? I study both questions in two independent ways:

* **Practical decoding:** minimum-weight perfect matching (MWPM), using PyMatching.
* **Optimal decoding:** a statistical-mechanical mapping to disordered spin and gauge models on the
  Nishimori line, studied by Monte Carlo simulation with parallel tempering.

The project started with perfect syndrome measurements and is now being extended to faulty ones.
Thresholds come from finite-size scaling, and reported thresholds are benchmarked against exact
calculations or published reference values wherever available.

## Status

| phase | noise model | state |
|---|---|---|
| 1 | bit flips + erasure, perfect measurements, MWPM | done; reproduces published values |
| 2a | same noise, optimal decoder | done; reproduces published values |
| 2b | + readout errors, optimal decoder | **in progress:** mapping verified exactly; threshold not yet measured |

## Results so far

![Optimal vs MWPM trade-off](figures/tradeoff_optimal_vs_mwpm.png)

| erasure $e$ | MWPM (Phase 1) | optimal (Phase 2a) | optimal, literature |
|---|---|---|---|
| 0   | $0.1042 \pm 0.0002 \pm 0.0008$ | $0.1106 \pm 0.0008 \pm 0.0030$ | 0.10919(7) [[13]](docs/references.md) |
| 0.1 | $0.0887 \pm 0.0003 \pm 0.0013$ | $0.0930 \pm 0.0013 \pm 0.0011$ | 0.0924 [[10]](docs/references.md) |
| 0.2 | $0.0691 \pm 0.0003 \pm 0.0021$ | $0.0716 \pm 0.0018 \pm 0.0024$ | 0.0725 [[10]](docs/references.md) |
| 0.3 | $0.0475 \pm 0.0003 \pm 0.0012$ | $0.0499 \pm 0.0015$ (sys. not resolved) | 0.0498 [[10]](docs/references.md) |
| 0.4 | $0.0247 \pm 0.0003 \pm 0.0021$ | $0.0277 \pm 0.0011 \pm 0.0019$ | 0.0246 [[10]](docs/references.md) |

Thresholds $p_c$ for bit flips at erasure rate $e$, with perfect measurements. Uncertainties are
quoted as statistical ± systematic. The statistical error comes from a bootstrap of the
finite-size-scaling fit, the systematic error from the spread of crossings between lattice sizes;
"sys. not resolved" marks a point where that spread is not a reliable estimate. With erasure only, MWPM gives $e_c = 0.4989 \pm 0.0009 \pm 0.0013$, matching bond
percolation (1/2). The literature values for $e > 0$ are duality estimates, which are approximate.

* **Erasure is less damaging than unheralded errors.**  Knowing the location of an error provides valuable information to the decoder, allowing the code to tolerate substantial loss rates. $p_c$ falls from about 10.4% to 0 at $e = 1/2$, slightly above the straight
  line between the endpoints. This is why heralded loss is the "good" error in photonics.
* **MWPM is close to optimal** for this code and noise: 0.003–0.006 below the optimal threshold at every $e$.

Details: [Phase 1](docs/phase1_mwpm.md), [Phase 2a](docs/phase2a_rbim.md).

## How the results are checked

* **Literature:** Phase 1 and 2a thresholds are consistent with published reference values within the quoted uncertainties.
* **Exact enumeration:** Monte Carlo against brute-force partition functions on small lattices,
  with frustration, erasure and different space/time couplings.
* **Exact decoding check (Phase 2b):** on tiny spacetime lattices, the optimal decoder's
  probabilities, computed by brute force over error histories, equal the gauge model's partition
  functions to $10^{-11}$, including different flip and readout rates and erasure. Four deliberately
  wrong conventions all fail this test.
* **Nishimori identities:** the exact energy identity holds at every simulated point.
* **Equilibration:** runs started from the ordered and from random states must agree before data is used.
* **Limits stated:** each phase document lists what the results do not cover and what did not work.

## Exploratory: symmetry-preserving neural decoding

Alongside the threshold work, I am testing a neural decoder with the optimal decoder's symmetries
built in exactly. Read as a $\mathbb{Z}_2$ gauge theory (error chains are link fields, stabilizers
are gauge transformations, logical operators are Polyakov loops), the network's output is unchanged
when a stabilizer is added to its input and changes sign when a logical operator is added, as the
optimal decoder's log-likelihood ratio does. A translation-equivariant CNN supplies the rest.

First results, with perfect measurements, $p = 0.06$, $e = 0.1$:
* $L = 4$: logical failure rate 0.154, against 0.160 for MWPM and 0.149 for the exact optimal
  decoder (computed by brute force), closing approximately half of the logical-failure-rate gap between MWPM and optimal decoding (paired difference to
  MWPM $-0.006 \pm 0.002$).
* $L = 5$: 3–4% fewer logical failures than MWPM on 200 000 fresh samples when trained on freshly
  generated data; trained on a fixed data set, it overfits and does worse than MWPM.

Small lattices and a single noise point so far, and not yet tested like `src/`. Details:
[wip/lcnn/README.md](wip/lcnn/README.md); an interactive introduction:
[notebooks/gauge_covariant_decoding.ipynb](notebooks/gauge_covariant_decoding.ipynb).


## Current work: faulty measurements (Phase 2b)

With readout errors, errors become chains in 3D spacetime and optimal decoding maps to a
random-plaquette $\mathbb{Z}_2$ gauge model. Reference values at equal flip and readout rates:
$p_c \simeq 0.033$ on the Nishimori line [[15]](docs/references.md) (no published error bar), and
$0.0293 \pm 0.0002$ for minimum-weight decoding [[2]](docs/references.md), a lower bound. Next, each
step gated on the one before: sampling checks, a faster Monte Carlo kernel, the zero-erasure
threshold with errors, then how erasure lowers it. Details: [docs/phase2b_rpgm.md](docs/phase2b_rpgm.md).

## Roadmap

1. **Faulty measurements** (current): the steps above.
2. **Hardware-realistic noise** (next): circuit-level noise from explicit syndrome-extraction
   circuits, and loss as it occurs in photonic platforms (lost measurement outcomes, loss persisting
   over several rounds).
3. **Qudit $\mathbb{Z}_d$ codes** (later): qutrit toric code with erasure, diluted Potts/clock models.

Details and prior work: [docs/roadmap.md](docs/roadmap.md).

## Quick start

```
pip install -e .
pytest -q                                        # default suite (~1 min); pytest -m slow for the large exact checks
python scripts/validate_rpgm_exact.py --quick    # exact decoding <-> gauge-model check (~30 s)
```

## Layout

```
src/lossytoric/   toric.py, noise.py, decoder.py, simulate.py   lattice, noise, MWPM, logical failure rate
                  fss.py                                        finite-size-scaling fits and errors
                  rbim.py, rpgm.py                              stat-mech Monte Carlo (Phase 2a, 2b)
                  ml_bruteforce.py, validation.py               exact decoding <-> gauge-model check
scripts/          *_sweep.py, *_analyze.py, *_eqcheck.py, validate_rpgm_exact.py
tests/            exact checks, identities, decoder sanity, FSS on synthetic data
docs/             phase1_mwpm.md, phase2a_rbim.md, phase2b_rpgm.md, roadmap.md, references.md
results/ figures/ data/
wip/zd/           first steps towards qudit codes (not yet tested like src/)
Neural decoding (exploratory):
notebooks/, wip/lcnn/   gauge-covariant neural decoder (JAX + Optax)
```

## Use of AI tools

I developed this repository with help of AI coding assistants.
I defined the research questions, chose the methods and reviewed the results. I take
responsibility for the scientific content and correctness of the repository, including any errors.

## Licence

MIT. Questions or corrections are welcome: open an issue or email louisspatscheck@gmail.com.
