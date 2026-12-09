# Ising numerical experiment

This folder reproduces Figure 3 of the paper and generates the numerical
entries in Figure 2. The saved original trajectory measurements are included,
so recreating Figure 3 does not require running the full experiment again.

Run these commands from the repository root, after installing the repository's
Python dependencies:

```sh
python ising/verify.py
python ising/plot.py --l2
```

The plot command writes `ising/figures/ising_l1.pdf` and `.png`, the paper's
chosen full ell^1 comparison. `--l2` additionally writes the ell^2 alternative.
Both use the IBM palette, one shared vertical legend to the right, and text
sized to 10 TeX points at the paper width of 5.125 inches. The program checks
that no plot text is clipped. PDF metadata can change between renderings;
the plotted values and geometry are reproducible.

## Regenerate the experiments

The numerical engine is the original Numba implementation, not the unused C++
prototype that appears in the working archive. To rerun all 200 trajectories
in a new directory:

```sh
python ising/run.py --workers 4 --output ising/regenerated
python ising/plot.py --data ising/regenerated --output ising/regenerated-figures --l2
```

Full reruns are substantial. A short end-to-end check is:

```sh
python ising/run.py --ell 2 --m 4 8 --time-m 8 --runs 2 --burn 20 --end 40 --output ising/smoke-runs
python ising/plot.py --data ising/smoke-runs --output ising/smoke-figures
```

A matching cached run is reused. Different experiment settings require a new
output directory; the runner rejects mixing cached configurations.

### Exact settings and seeds

- Square periodic lattice: ell=4, 16 spins, 32 distinct undirected edges.
- Inverse temperature beta=0.45; external field h=0.25.
- One random-scan single-site heat-bath update per power iteration.
- Column-stochastic transition matrix; binary state indexing uses spin -1
  for a zero bit, with vertex (r,c) assigned bit `r*ell+c`.
- Budgets: 64, 128, 256, 512, 1000, 2000, 4000, 8000, 16000, 32000.
- Ten runs of each method at each budget; t=20000, burn-in t_b=10000.
- The right panel uses budget m=2000 and the saved checkpoint schedule.
- Run `r` starts from the standard basis vector at
  `numpy.random.default_rng(20261122+r).integers(65536)`.
  Both methods and every budget use that same start for a given run.
- Compression seed: `20261122 + r*100003 + m*31`, initialized once at the
  beginning of each trajectory using the separate Numba random generator.
- Deterministic ties use first occurrence in the deterministic CSC discovery
  order. Pivotal sampling visits small entries in that same discovery order.
- The deterministic trajectory is held fixed after its maximum coordinate
  change falls below 2e-14 (after at least 21 iterations). This numerical
  stopping rule is recorded in the original experiment configuration.

The ten Ising runs vary their initial configurations as well as their random
compression streams. They are not ten repetitions from one shared fixed
initial configuration. Within each run, the two methods use the same start.

## Error arrays and summaries

Each `data/ising/m*_r*_METHOD.npz` contains:

- `result[checkpoint, raw_or_average, metric]`, with raw/average indices 0/1
  and metric indices 0/1/2 for ell^2, total variation, and magnetization error.
- `l1_error = 2*result[:,:,1]`, the full ell^1 error.
- `seed`, `start`, `m`, `stopped`, and `max_mass_error`.

The average at time t is exactly `(x_(t_b+1)+...+x_t)/(t-t_b)` and is undefined
(NaN) through burn-in. It is not subsequently sparsified. Curves show means
of individual-run norms; shaded intervals are the 20th and 80th percentiles,
not confidence intervals. The ell^1 best m-sparse stochastic baseline is
`2*sum(v_sorted[m:])`; the ell^2 baseline is
`sqrt(sum(v_sorted[m:]**2)+sum(v_sorted[m:])**2/m)`.

`verify.py` checks all 200 saved trajectories, stationarity, detailed balance,
column sums, seeds, and saved ell^1 conversion. It independently regenerates
both the Gibbs vector and transition matrix and compares them to the frozen
certified model, with exact sparse indices and a componentwise relative
roundoff allowance of 64 machine eps (about 1.42e-14), with zero absolute
tolerance. This accommodates small cross-platform differences in `exp()` and
positive-sum normalization, rather than changes to the model. The report
records the actual maximum differences and whether regeneration was bitwise
identical. This numerical allowance is not used in the mixing-time certificate.

It then replays three original trajectories through the first 200 iterations
using the frozen original matrix and Gibbs vector from `mixing/ising/`.
Those replay comparisons remain bitwise exact, separating algorithm and RNG
checks from model-generation roundoff. It also checks pivotal support,
mass preservation, and empirical unbiasedness. For the longer original
compression diagnostic suite, run:

```sh
python ising/test_compression.py
```

## Figure 2 matrix

```sh
python ising/model.py --ell 2 --output ising/figure2
```

`figure2/matrix-entries.tex` contains the 16-by-16 array with blank zeros,
entries rounded to hundredths, and blue shading proportional to magnitude.
Vertices in this illustrative array are ordered cyclically around the square,
as in the paper, rather than the builder's general row-major convention.
It uses the paper's macro
`\newcommand{\shadeentry}[2]{\cellcolor{IBM_blue!#1}#2}` within its existing
square-bracket display. The 2-by-2 periodic lattice has two distinct neighbors
per site; edges are not counted twice. The default ell=4 model builder also
regenerates the reference transition matrix and Gibbs vector:

```sh
python ising/model.py
```

The exact mixing-time certificate (631 updates) is packaged separately under
the repository's certificates material. This experiment README does not treat
an eigensolver estimate alone as a mixing-time certificate.

## Provenance and environment

The numerical trajectory loop and compression algorithm came from
`work/replot/experiments.py` and `work/replot/compression.py`. Plot helper
functions came from `work/replot/make_plots.py`. `provenance.json` records
original source hashes. Packaging changes separate the model builder, runner,
and plotting entry points and remove the obsolete Twitter experiment branch;
they do not change the iteration or compression loop.

`original-environment.json` records the environment used for the saved runs
(Python 3.11, NumPy 2.4.6, SciPy 1.17.1, Numba 0.65.1, Matplotlib 3.11.0).
For bitwise archived trajectory replay, use that NumPy/Numba pair and the
frozen original model, as `verify.py` does. Newly generated model floats may
differ by a few ulps across operating systems or CPU architectures, even with
the same package versions; freshly generated seeded trajectories need not
therefore be bitwise identical. The model comparison uses the strict roundoff
allowance described above. No machine-specific absolute path or precompiled
binary is needed.
