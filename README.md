# Random sparsification in the power method

Reproducible code for **A gap between randomized and deterministic
sparsification in the power method**, by Jackie Lok, Jonathan Weare, and
Robert J. Webber.

The repository contains the Ising and personalized PageRank experiments,
saved measurements for recreating the current figures, the LaTeX drawings,
and the computations certifying the reported mixing times. All transition
matrices use the column-stochastic convention.

## Setup

The validated environment is Python 3.11. Create a fresh environment and install
the pinned numerical packages:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run commands below from the repository root. Numba compiles the numerical
kernels on first use. The optional LaTeX drawings require `pdflatex`,
`standalone`, TikZ, `amsmath`, `bm`, and `colortbl`.

## Recreate the figures from saved measurements

```sh
python ising/plot.py --l2
python pagerank/plot.py
python artwork/build.py
```

The saved measurements avoid rerunning the long experiments just to recreate
a plot. The chosen error metric is the full ell^1 distance, not total
variation. The Ising code also saves the ell^2 alternative. Plotting uses the
IBM palette and the paper's 10-point type size at a width of 5.125 inches.

| Paper figure | Contents | Source |
| --- | --- | --- |
| 1 | Fill-in and sparsified iterates | `artwork/figure1.tex` |
| 2 | Rounded, shaded Glauber matrix | `artwork/figure2.tex`; `ising/model.py --ell 2` generates its entries |
| 3 | Ising error versus sparsity and iteration | `ising/plot.py` |
| 4 | Notre Dame PageRank, theta=0.85 and theta=1 | `pagerank/plot.py` |
| 5 | Deterministic counterexample | `artwork/figure5.tex` |
| 6 | Lazy directed four-cycle | `artwork/figure6.tex` |

The drawings omit captions; captions belong to the manuscript.

## Regenerate the experiments

The Ising model has 16 spins on a 4-by-4 torus, inverse temperature 0.45,
and external field 0.25. It uses ten paired starting configurations,
20,000 iterations, and burn-in 10,000:

```sh
python ising/run.py --workers 4 --output ising/regenerated
python ising/plot.py --data ising/regenerated --output ising/regenerated-figures --l2
```

For PageRank, download and preprocess the Notre Dame graph, then run an
experiment profile:

```sh
python pagerank/prepare_model.py
python pagerank/run_experiments.py --profile ten-seeds --workers 6
```

The restart is SNAP vertex **26692** (zero-based original ID). Dangling
vertices are redirected to this vertex **before** restricting to the largest
strongly connected component and renormalizing the retained outgoing edges.
The resulting matrix has **311,369 states and 1,607,876 nonzeros**.

Two profiles are kept distinct:

| Profile | Total iterations | Burn-in | Random compression seeds | Status |
| --- | ---: | ---: | ---: | --- |
| `paper-five-seeds` | 200,000 | 180,000 | 5 | Archived former comparison |
| `ten-seeds` | 200,000 | 100,000 | 10 | Completed; saved measurements used by the current manuscript and default plot |

Both compare theta=0.85 on the left and theta=1 on the right, with the same
restart vector and budgets. Ten seeds means ten random compression streams,
not ten restart vertices. The two methods share a starting configuration
within each Ising replicate; different replicates have different starts.

The full experiments take hours. The numerical runners preserve the original
compression algorithms and seed schedules. See [ising/README.md](ising/README.md)
and [pagerank/README.md](pagerank/README.md) for exact commands, checkpoints,
averaging windows, output arrays, tie handling, and short smoke runs.

All 176 trajectories in the ten-seed ensemble completed and passed validation.
The saved tables include both L1 and L2 errors; the first five random seeds
reproduce the former experiment's final states and random-number states
bit for bit. The changed averaging window affects the average, not the
underlying power trajectory.

The remaining initialization bias at theta=1 is bounded by 2.7e-7 in L1 for
the averaged iterate, uniformly in the sparsity budget. It is below one
quarter of the smallest plotted mean error; initialization bias at theta=0.85
is negligible. The [bias calculation](pagerank/bias/README.md) includes a
quick sum of frozen point certificates and optional full regeneration:

```sh
python pagerank/bias/certify_average_bias.py
```

## Verify the mixing times

The certified mixing times, under the paper's contraction-coefficient
definition, are:

| Matrix | Exact mixing time |
| --- | ---: |
| Ising Glauber dynamics | 631 |
| Notre Dame PageRank, theta=0.85 | 5 |
| Notre Dame transition matrix, theta=1 | 25,758 |

These claims use upper and lower certificates rather than an eigensolver
estimate alone. Ising uses spatial symmetry and a trace bound; Notre Dame
uses a low-rank approximation with explicit residual bounds and a witness
at the preceding iteration. [mixing/README.md](mixing/README.md) distinguishes
checking saved certificate inequalities, independently rechecking the bounds,
and regenerating the expensive matrix powers.

The larger Notre Dame certificate inputs are supplied as a checksummed
release asset. For this private development repository, an authenticated
GitHub CLI can retrieve it:

```sh
gh release download certificates-v1 --repo rjwebber/random-sparsification-power-method \
  --pattern notre-dame-certificate.tar.gz --dir mixing/artifacts
```

The graph itself is downloaded from SNAP by `pagerank/prepare_model.py`;
its source, checksum, and exact preprocessing are recorded with that code.

## Checks and provenance

```sh
python ising/verify.py
python pagerank/prepare_model.py
python pagerank/selftest_runner.py
python mixing/smoke_test.py
python verify_manifest.py
```

The checks cover saved Ising trajectory replays, mass and support invariants,
random sampling, restartable PageRank trajectories, and certificate fixtures.
The full scientific reruns are separate from these short checks. Continuous
integration runs the short checks and recreates the plots from saved data.

Each component records the original scientific source and its hashes.
`MANIFEST.json` records SHA-256 hashes of the versioned files. Floating-point
and random-number details can vary across library versions and platforms;
use the pinned environment for comparisons with the archived trajectories.

## Citation and licensing

See [CITATION.cff](CITATION.cff) for the authors and accompanying paper title.
A redistribution license has not yet been selected. The Notre Dame graph
comes from the [SNAP data collection](https://snap.stanford.edu/data/web-NotreDame.html);
the download script retains the source attribution.

