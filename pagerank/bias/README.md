# Initialization bias of the ten-seed PageRank experiment

Random sparsification is unbiased in exact arithmetic, so the initialization
bias of the averaged iterate is the average ordinary-power error vector:

    E[average x]-v = (1/100000) sum_(s=100001)^200000 (Q^s r-v).

This folder bounds its ell^1 norm uniformly in the sparsity budget. It does
not bound additional floating-point bias of the sparsified implementation.

## Recombine stored point certificates (quick)

```sh
python pagerank/bias/certify_average_bias.py
```

The fresh report is written to `pagerank/bias/output/`; the supplied report
and frozen inputs are left unchanged.

The frozen ordinary-power report includes forward-error and stationary-reference
allowances at 54 times up to 180000. The [exact mixing certificate](../../mixing/notre_dame/source/exact-mixing-certificate.json)
gives half-contraction every 25758 steps. At each time, the script chooses the best
propagated point bound, then sums those bounds using exact rational arithmetic.
The triangle inequality yields

    ||E[average x]-v||_1 <= 2.6169406672277696e-7 < 2.7e-7.

The report records both input hashes. This quick operation does not regenerate
the graph propagations underlying either input certificate. The mixing-time
certificate has its own independent/full verification commands elsewhere in
the repository.

## Regenerate the ordinary-power certificates (optional and expensive)

Use the prepared graph and a certified stationary reference from the PageRank
portion of the repository. Commands below are written relative to a repository
root; this folder is installed under `pagerank/bias/`.

```sh
python pagerank/bias/regenerate_ordinary_points.py \
  --model pagerank/model --reference pagerank/references/theta100 \
  --output pagerank/bias/output/ordinary

python pagerank/bias/certify_average_bias.py \
  --ordinary pagerank/bias/output/ordinary/ordinary-power-status.json \
  --output pagerank/bias/output/regenerated-average-bias.json
```

The generator starts from the same standard basis vector at original SNAP
vertex 26692, compact index 26472, and recomputes all 54 point times from scratch.
It uses the original balanced incoming sparse-product kernel byte for byte.
The error argument is unchanged: a gamma(depth+8) per-step allowance covers
reciprocal, product, and balanced-sum error; stochastic nonexpansiveness propagates
this into a forward ell^1 bound, with stationary-reference and metric allowances
added. The driver unifies the original continuation stages and parameterizes
their file paths. It preserves exact uniform-column probabilities and requires
the validated graph's pinned Q checksum. The model and reference are never modified.

The full 180000-step propagation is substantial (roughly 10--15 minutes on the
original laptop); no full rerun was launched during packaging. Each point
commits a checkpoint. Repeating the same command with `--resume` resumes from
the latest complete point. Different settings or sources require a new output
directory.

Verify the frozen stationary reference independently first, or supply a newly
built certified reference from `pagerank/build_references.py`. The point
generator uses that reference's certified epsilon; it does not treat an
eigensolver or residual alone as a stationary-error certificate.

For a short real-graph check, add `--end 1000` to the first
command and use a separate output folder. Such a shortened run is only a
generator check and does not establish the quoted full-window bound.

`source-origin.json` records the original diagnostic source hashes and the
unchanged extracted kernel hash. Slight rounding differences between numerical
platforms can alter measured point values; regenerated bounds include their
own forward-error allowances rather than assuming bitwise agreement.
