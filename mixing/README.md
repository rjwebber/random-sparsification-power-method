# Mixing-time certificates

These programs use the paper's coefficient

    alpha_1(A^t) = max_{i,j} ||A^t(:,i)-A^t(:,j)||_1 / 2

for an irreducible column-stochastic matrix. A lower bound strictly above
1/2 at time t-1 and an all-column upper bound at most 1/2 at time t certify
the exact integer mixing time. The computations enclose finite-precision
error rather than assuming numerical eigenpairs are exact.

Run the commands below from the repository root. Dependencies are NumPy,
SciPy, mpmath, and Numba; install the repository requirements first. Set
`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` for predictable resource use.

## Quick semantic checks

```sh
python mixing/smoke_test.py
```

This uses exact rational arithmetic to check eight perturbed/unperturbed
four- and five-state first-hitting identities and error bounds, tests a
signed sparse-product roundoff allowance against exact arithmetic, and
checks the appendix's lazy directed four-cycle (mixing time 2). It does not
claim to verify the large data sets.

## Ising: exact mixing time 631

```sh
# Recheck coefficient intervals, the time-630 lower bound, and the
# all-pair time-631 bound using the frozen trace and Ritz candidates:
python mixing/verify_ising.py

# Recompute every input, including the positive orbit trace:
python mixing/verify_ising.py --rebuild
```

The model is the 4 by 4 periodic torus with beta=9/20 and h=1/4, updated
one uniformly selected spin at a time. The symmetric similarity transform
S is a positive contraction. Its trace satisfies

    tr(S^200) = sum_r orbit_size(r) ||S^100 e_r||_2^2.

The torus has 402 orbits of spin configurations under the 384 spatial
automorphisms. The trace controls every omitted spectral mode; completeness
of the 24 Ritz candidates is not assumed. A block-pinching estimate and
an explicit all-pair bound yield the upper certificate. A propagated
all-minus/all-plus difference gives the lower certificate. Further proof
details are in [ising/README.md](ising/README.md).

`ising/frozen-inputs.json` pins the shipped matrices, Gibbs vector, Ritz
candidates, orbit data, and trace. Outputs go to `mixing/output/ising`;
the frozen inputs are not modified. Rebuilding needs several hundred MB
of working memory and is more expensive than the quick recheck. Final
scalar values may differ slightly across numerical libraries, while the
strict inequalities are what the verifier requires.

## Notre Dame, theta=0.85: exact mixing time 5

Prepare the graph using `pagerank/prepare_model.py`, then run:

```sh
python mixing/verify_theta085.py --model pagerank/model
```

This checks that the repaired and restricted graph is strongly connected,
and that the four-step Q-column supports from original vertices 26692
and 253644 are disjoint. Thus alpha_1(A^4)=0.85^4>1/2, whereas the shared
restart gives alpha_1(A^5)<=0.85^5<1/2. The comparison of these scalar
powers uses exact fractions.

## Notre Dame, theta=1: exact mixing time 25,758

The graph has 311,369 vertices and 1,607,876 nonzeros. Its target
transition coefficients are exact 1/outdegree(j), with the binary64
representations used for numerical products. The model hash is
`7893ac3f9558b209511723687472cc664e59c732af688c7a3e56778bd533bf85`.

The 42 MB supporting archive is a release asset rather than a Git-tracked
file. Put `notre-dame-certificate.tar.gz` next to
`mixing/artifacts/manifest.json` after downloading the repository's
supporting-data release. The manifest pins the archive and each extracted
array by SHA-256. No graph or model download is performed by the verifier.

```sh
# Seconds: recombine the saved certificates and check final inequalities.
python mixing/verify_notre_dame.py --model pagerank/model --level cached

# Also recompute strict residual bounds and the exact-integer hull and
# all 55 anchor-pair checks. Saved kernel propagations are still inputs.
python mixing/verify_notre_dame.py --model pagerank/model --level independent

# Complete verification from the graph and supplied finite-rank candidate:
# additionally redo 25,757 witness steps, 4,096 killed-kernel steps, and
# 11,000 forward steps for the 60 saved landmark columns. This is costly.
python mixing/verify_notre_dame.py --model pagerank/model --level full
```

**Only `full` recomputes the graph propagations.** `cached` and
`independent` explicitly rely on the corresponding checksummed stored
propagations; they are useful for reviewing the certificate and checking
its arithmetic, rather than replacing complete regeneration. The full
mode may take minutes to tens of minutes and needs several hundred MB
of memory. It writes checkpoints only within its output directory.

The supplied finite-binary candidate has the form

    S_t = pi 1^T + U diag(lambda^t) W^T.

Seven nonstationary modes and an exact-integer convex-hull enclosure with
11 anchors bound the diameter of every column of S_t. Explicit bounds on
the left, right, and stationary residuals control departure from invariant
subspaces. A first-hitting argument using 32 landmarks bounds
`||Q^t-S_t||_1` globally. The preceding-step signed witness supplies the
lower bound. Neither the eigenvalue accuracy of the candidate nor the
output of the geometric construction is a premise: residuals and hull
inequalities are checked a posteriori.

The recorded values are

- alpha_1(Q^25757) > 0.500004024256141;
- alpha_1(Q^25758) < 0.4999946569102876.

Original proof sources are in `notre_dame/source`, with their origin
hashes recorded in `notre_dame/source-origin.json`. The wrapper stages
their original relative directory layout in `mixing/output/notre-dame`,
keeping their bound logic and source-hash checks intact. In full mode,
one historical bitwise-replay assertion is converted into a diagnostic;
the lower-bound error allowance and strict comparison are unchanged.
The historical absolute path label in the saved lower report is replaced
by a relative model label. These packaging changes are documented in the
origin manifest. The frozen source reports are not overwritten.

The finite-rank and convex-hull candidates are supplied as certificate
inputs. Re-discovering them with ARPACK and geometric algorithms is not
required to reproduce the proof; the candidate builder is included only
for provenance and is not a supported regeneration command.

### Stationary-reference residual certificate

```sh
python mixing/certify_hub_1024.py --model pagerank/model --output mixing/output/hub
```

This separate short computation establishes a common mass at the restart
hub after 1,024 steps, giving the residual-to-stationary-error factor used
when validating the experiment's reference vector. Its loose mixing-time
upper bound is **not** the exact 25,758 result. The original numerical
argument and exact-rational fixture are unchanged; only file paths are
parameterized. The origin hash is in `notre_dame/hub-origin.json`.

## Maintainer: create the supporting-data release asset

```sh
python mixing/package_local_artifacts.py --source /path/to/original/notre-dame-exact-mixing
```

The command checks every original array against the recorded origin
hashes, then creates the archive and its manifest. All release arrays are
preserved byte for byte. No exploratory checkpoints or other graph data
are included. The full archive expands to about 224 MB.
