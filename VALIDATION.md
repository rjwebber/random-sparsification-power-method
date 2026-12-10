# Validation of the initial archive

The initial archive was checked on December 9, 2026 with Python 3.11 and
the versions in `requirements.txt`. Validation used a separate copy containing
only versioned files, with no access to the original experiment directories.
The Notre Dame supporting archive was supplied separately, as it will be
through the GitHub release.

Passed checks:

- All versioned file checksums and Python source syntax.
- All 200 archived Ising measurements, three bitwise trajectory replays,
  stationarity, detailed balance, mass, support, and sampling checks.
- Ising L1 and L2 figure regeneration from the archived measurements.
- Fresh Notre Dame download and preprocessing, with every original
  scientific array checksum matching; 311,369 states and 1,607,876 nonzeros.
- Eight PageRank checkpoint/RNG recovery cases, averaging boundaries,
  deadline pause/resume, and rejection of incompatible checkpoints.
- PageRank L1 and L2 figures from the saved five-seed experiment.
- Exact-rational certificate fixtures and the lazy directed four-cycle.
- Ising certificate recheck using frozen trace and Ritz inputs: lower bound
  0.5002354731121132 at time 630 and upper bound 0.4999014393487215 at time 631.
- Full-graph support certificate for PageRank at theta=0.85: exact mixing time 5.
- Notre Dame cached certificate recombination: lower bound 0.500004024256141
  at time 25,757 and upper bound 0.4999946569102876 at time 25,758.
- Standalone compilation and visual inspection of LaTeX Figures 1, 2, 5, and 6.

Component checks additionally cover the short fresh experiment pipelines and
rebuilding both PageRank stationary references with fresh residual certificates.
See `pagerank/VERIFICATION.json` and `mixing/verification-summary.json`.

The costly complete experiment ensembles and complete mixing-time matrix-power
regenerations were not repeated during packaging. Commands to perform them
are included. Cached certificate checks explicitly retain the frozen
propagations as inputs; they are not described as full regeneration.

## Completed ten-seed update

The replacement Notre Dame ensemble completed all 176 trajectories with
100,000 burn-in iterations and 200,000 total iterations. All 352 final-error
rows and 64 ensemble groups passed validation. All 96 eligible final-state
and random-number-state comparisons with the former experiment matched
bit for bit. Both L1 and L2 plots regenerated from the versioned ten-seed
tables match the completed-run PNGs exactly. Those tables now drive the
default PageRank plot and Figure 4 in Overleaf.

The initialization-bias audit bounds the actual averaged theta=1 trajectory
by 2.6169406672277696e-7 in L1, uniformly in the sparsity budget. It combines
frozen point and mixing certificates with exact rational summation. The
optional ordinary-power certificate generator passed a real-graph 1,000-step
check, matching the original measured error and upper bound bit for bit;
its full 180,000-step regeneration was not launched during this update.
