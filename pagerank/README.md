# Notre Dame PageRank experiment

These scripts reproduce the PageRank comparison for the same fixed restart
vertex at persistence probabilities `0.85` and `1.0`. Only the random
sparsification seeds vary between replicates; the restart vertex does not.

Commands below are run from the repository root with Python 3.11 and the
top-level requirements installed. The trajectory runner uses POSIX file locks
and has been tested on macOS; Linux is also supported. Native Windows is not
supported by the runner (use WSL).

## Recreate the displayed figure immediately

```bash
python pagerank/plot.py
```

This requires no graph download and writes both `notre_dame_scc_l1` and
`notre_dame_scc_l2` as PDF and PNG under `pagerank/output/saved-figures`.
It uses the saved, independently rescanned error tables for the completed
**ten-seed** experiment, with `t_b = 100000` and `t = 200000`.
All 176 trajectories and 352 final error measurements passed validation.
The former five-seed comparison remains available for an explicit comparison:

```bash
python pagerank/plot.py --summary pagerank/saved/paper-five-seeds --output pagerank/output/five-seed-figures
```

## Prepare exactly the paper's graph

```bash
python pagerank/prepare_model.py
python pagerank/nd_scc_model.py
```

The first command downloads the SNAP file from
<https://snap.stanford.edu/data/web-NotreDame.html>, verifies the gzip SHA256,
and performs these operations in this order:

1. Read the original zero-based vertex IDs and directed hyperlinks.
2. Redirect every original dangling column to vertex **26692**.
3. Keep the largest strongly connected component of that repaired graph.
4. Keep internal edges and assign each outgoing internal edge equal weight.

The resulting column-stochastic matrix `Q[destination, source]` has
**311369 vertices and 1607876 stored entries**. The restart vertex's compact
ID is **26472**. Original IDs are saved in `model/global_ids.npy`.
The generated scientific arrays must match every original NPY checksum in
`expected-model.json`; preparation fails otherwise. This explicitly rules out
restricting the original graph to its SCC before dangling repair.

To use an already downloaded input:

```bash
python pagerank/prepare_model.py --source /path/to/web-NotreDame.txt.gz
```

The input gzip is 3.5 MB; generated model files occupy about 25 MB. The SNAP
data are downloaded from their original provider rather than included here.

## Check the complete pipeline on a short run

```bash
python pagerank/run_experiments.py --profile smoke --workers 2
python pagerank/postprocess.py --output pagerank/output/smoke
```

The smoke profile uses `t_b = 20`, `t = 60`, budgets `8,32`, two random
replicates per matrix and budget, and one deterministic trajectory. It is a
pipeline check, not a replacement for the publication data. The runner first
performs eight on-disk checkpoint/recovery checks, testing both matrices,
both methods, budgets `8,1000`, the averaging boundary, exact RNG restoration,
deadline pause/resume, and rejection of incompatible checkpoints.

## Repeat the numerical experiments

```bash
# Paper experiment: ten compression seeds, 100000 burn-in, 200000 total.
python pagerank/run_experiments.py --profile ten-seeds --workers 6
python pagerank/postprocess.py --output pagerank/output/ten-seeds

# Former five-seed comparison, retained for comparison.
python pagerank/run_experiments.py --profile paper-five-seeds --workers 6
python pagerank/postprocess.py --output pagerank/output/paper-five-seeds
```

Both profiles use budgets `8,32,100,320,1000,3200,10000,32000`, the same
restart, and one deterministic trajectory per matrix and budget. The ten-seed
profile contains 176 trajectories; the five-seed profile contains 96.
The average is exactly `x_(t_b+1),...,x_t`; `x_(t_b)` is excluded.

Compression seeds are
`20261205 + round(100*theta)*1000003 + 31*m + replicate*100003`, with
replicates numbered from zero. The first five random seeds agree across the
profiles. Sparsification is performed after the matrix product. Deterministic
compression retains the largest entries and redistributes discarded mass
uniformly among them. Random compression preserves large entries and uses
ordered pivotal sampling of the remaining entries; it is not weighted sampling
without replacement.

Runs checkpoint every 1000 iterations, retaining the sparse iterate, averaging
accumulator and Numba MT19937 RNG state. The default controller stops after
12 hours with a resumable, explicitly incomplete status; adjust this with
`--max-wall-seconds`. Repeating the identical command resumes saved work.
`Ctrl-C` requests a checkpointed stop. No incomplete ensemble is plotted by
the postprocessor. Scientific settings and source hashes are recorded in
`plan.json`; incompatible reuse is rejected.

The runner intentionally uses Numba's private RNG state interface for exact
restart recovery. Use the pinned Numba and NumPy versions for the strongest
trajectory reproducibility. Changes in libraries or platforms can change
individual random trajectories; graph and error validation remain explicit.

## Stationary references and error checks

Two frozen reference vectors and their certified error bounds are included:
`1.685327303387551e-13` for `theta=0.85` and
`1.951069111191358e-9` for `theta=1`. They permit immediate replotting.

```bash
# Fresh balanced residuals independently check the saved vectors.
python pagerank/build_references.py --verify-saved

# Rebuild both approximate solutions and certify their fresh residuals.
python pagerank/build_references.py --output pagerank/output/rebuilt-references

# Use those rebuilt vectors when rescanning a completed experiment.
python pagerank/postprocess.py --output pagerank/output/ten-seeds \
  --references pagerank/output/rebuilt-references
```

The `theta=0.85` certificate bounds stationary error by the residual divided
by `0.15`. The `theta=1` certificate uses the certified hub minorization
factor in `references/hub-certificate.json`; solver convergence alone is never
treated as a certificate. Regenerate that minorization with
`python mixing/certify_hub_1024.py --model pagerank/model --output mixing/output/hub`. The reference builder uses seed-killed occupation
equations with ILU/GMRES for `theta=1`, followed by balanced power refinement.
Rebuilt vectors need not be bitwise identical to the frozen vectors; each
receives its own independently calculated error bound.

The exact mixing times, **5** and **25758**, are certified separately in the
[mixing certificate documentation](../mixing/README.md). The older `mixing_time_upper` fields in
the frozen reference manifests describe the conservative certificate used
when these vectors were generated; they are not the exact mixing-time claim.

Postprocessing saves individual L1 and L2 errors, certified intervals, mean
errors, 20th/80th percentile bands, approximation baselines and comparisons
between the first and second halves of the averaging window. It checks every
result/snapshot checksum, probability mass and support size, averaging count,
and the best-sparse lower bound before rendering either metric. L1 is the
paper's displayed metric. The curves use the IBM palette, 10-point body-sized
text, centered panel titles and a vertically centered legend on the right.

## Included saved results

The remaining initialization bias is checked separately in
[bias/README.md](bias/README.md). For theta=1 and the actual averaging window,
the L1 norm of the expected averaged error is below 2.7e-7, uniformly in the
sparsity budget. This is below one quarter of the smallest plotted mean
averaged randomized error, but should not be described as zero. It does not
explain the large separation from deterministic sparsification. This bound
concerns initialization in the mathematical algorithm, separately from
stationary-reference uncertainty and floating-point effects.

`saved/ten-seeds` contains the final errors, iteration diagnostics, averaging
diagnostics, ensemble summaries, sparse baselines, settings and provenance
for the completed ten-seed experiment. It is the default figure input.
All 96 terminal-state and RNG-state comparisons with the earlier runs passed
bit for bit. Changing the averaging window does not change the underlying
power trajectory. The 100,000 averaged iterates are exactly
`x_100001,...,x_200000`.

`saved/paper-five-seeds` retains the former five-seed comparison with
`t_b = 180000`. No large trajectory checkpoint is committed to Git.
Paths in the saved validation reports are relative provenance labels, not
runtime dependencies. Saved tables and the packaged references suffice for
plot generation; complete trajectories can be regenerated with the matching
experiment profile.
