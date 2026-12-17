# Reproduction checks

The release was checked from a clean copy of the versioned files using Python
3.11 and the dependencies in `requirements.txt`.

## Figures

`python reproduce_figures.py` rebuilt all five figures. Figures 3 and 4
matched the manuscript PDFs pixel for pixel at 300 dpi. Figures 1, 2 and 5
compiled from the manuscript drawing commands. The 16-by-16 matrix and
shading in Figure 2 matched `ising/model.py --ell 2` entry for entry.

## Experiments

- Ising checks covered all 200 saved runs, three bitwise replays, stationarity,
  detailed balance, probability mass, support size and pivotal sampling.
- Notre Dame preprocessing reproduced the pinned graph arrays for 311,369
  states and 1,607,876 nonzeros. Checks covered all 176 trajectories, 352
  final-error rows, checkpoint recovery and both stationary references.
- Short fresh runs of both experiments completed and produced figures. Full
  experiment rerun instructions are in the [Ising](ising/README.md) and
  [PageRank](pagerank/README.md) guides.

## Certificates

| Model | Verified mixing time | Check |
| --- | ---: | --- |
| Ising | 631 | Frozen trace and Ritz inputs give a lower bound of 0.5002354731121132 at 630 and an upper bound of 0.4999014393487215 at 631. |
| PageRank, θ = 0.85 | 5 | Disjoint four-step column supports and the five-step contraction bound. |
| PageRank, θ = 1 | 25,758 | The cached certificate gives a lower bound of 0.500004024256141 at 25,757 and an upper bound of 0.4999946569102876 at 25,758. |

The [mixing-time guide](mixing/README.md) gives commands for rechecking the
saved inputs and independently regenerating the numerical propagations.
The [PageRank bias check](pagerank/bias/README.md) gives an ℓ¹ initialization
bias bound of 2.7e−7 for the averaged θ = 1 iterate.

Run `python verify_manifest.py` to check the versioned file hashes.
