# Random sparsification in the power method

Code and data for *A gap between randomized and deterministic sparsification
in the power method*, by Jackie Lok, Jonathan Weare, and Robert J. Webber.

## Recreate the figures

Install Python 3.11 and a TeX distribution with `pdflatex`, the `standalone`
class, TikZ, `amsmath`, `amssymb`, `bm`, and `colortbl`. From the repository root,
run

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce_figures.py
```

This writes `figures/figure1.pdf` through `figures/figure5.pdf` using the saved
experiment measurements and standalone LaTeX drawings. The figure command
runs offline after setup. Use `--output PATH` to choose another folder.

Figures 3 and 4 report root mean squared ℓ¹ errors across replicates.

| Figure | Contents | Source |
| --- | --- | --- |
| 1 | Fill-in and sparsified iterates | `artwork/figure1.tex` |
| 2 | Rounded, shaded Glauber matrix | `artwork/figure2.tex` |
| 3 | Ising errors versus sparsity and iteration | `ising/plot.py` |
| 4 | Notre Dame PageRank, θ = 0.85 and θ = 1 | `pagerank/plot.py` |
| 5 | Deterministic counterexample | `artwork/figure5.tex` |

## Repeat the experiments

- [Ising](ising/README.md) gives the full and smoke-run commands for the
  4-by-4 torus at inverse temperature 0.45 and field 0.25. The saved plot uses
  ten starts, 20,000 iterations and burn-in 10,000.
- [PageRank](pagerank/README.md) gives the graph preparation, full and
  smoke-run commands, and stationary-reference checks. The saved plot uses
  ten compression seeds, 200,000 iterations and burn-in 100,000, with the
  same original SNAP restart vertex 26692 in both panels. The graph is
  downloaded from [SNAP](https://snap.stanford.edu/data/web-NotreDame.html).
- [Mixing-time certificates](mixing/README.md) give the checks for exact
  times 631 (Ising), 5 (PageRank at θ = 0.85) and 25,758 (θ = 1). The
  42 MB Notre Dame certificate input archive is in the `certificates-v1`
  GitHub release. Its checksum is recorded in `mixing/artifacts/manifest.json`.

The full numerical runs take hours. See [VALIDATION.md](VALIDATION.md) for
the checks performed and [CITATION.cff](CITATION.cff) for citation details. Run
`python verify_manifest.py` to check the versioned file hashes.

A redistribution license is pending.
