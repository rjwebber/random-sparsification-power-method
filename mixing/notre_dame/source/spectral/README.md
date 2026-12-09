# Low-rank power enclosure

`lowrank-model.npz` defines the explicit floating-parameter matrix

\[
 S_t=\pi\mathbf1^T+U\operatorname{diag}(\lambda^t)W^T.
\]

There are seven nonstationary columns in U and W. Each saved floating
parameter is treated as an exact real number. ARPACK convergence and the
eigenvalue interpretation are not assumptions in the certificate: all
required invariance defects are bounded separately.

`lowrank-model.json` records bounds for

- the columnwise l1 residuals of `Q U - U diag(lambda)`;
- the rowwise sup residuals of `W.T Q - diag(lambda) W.T`;
- the l1 residual of `Q pi - pi`;
- the l1 diameter of every column of `S_t` for t=25757 and 25758.

The matrix Q in these calculations has exact target entries 1/outdegree(j).
Sparse products use balanced binary summation. The residual bounds include
representation, multiplication, summation, and subtraction roundoff, with
unit roundoff 2^-53. The source matrix's stored entries were checked to be
exactly the ordinary binary64 representations of 1/outdegree(j).

## Global low-rank diameter

`hull-enclosure.npz` contains 11 anchor state IDs, eight anchor indices and
eight nonnegative weights per original state, and seven coordinate error
bounds. The exact convex weights are the saved nonnegative weights divided
by their exact sum. For each original state j,

\[
 |W(j,l)-\sum_c a_{jc}W(c,l)|\le e_l.
\]

Qhull and Delaunay provide candidate weights only. The final inequality is
verified a posteriori for every state. Its allowance includes finite
summation and the weights' mass normalization. Consequently every column
of S_t lies within l1 distance

\[
 \eta_t=\sum_l\|U_l\|_1\lambda_l^t e_l
\]

of a convex combination of its 11 anchor columns. The full l1 diameter is
at most the largest of the 55 anchor-pair distances plus 2 eta_t. Outward
integer-power intervals and arithmetic error allowances are included.

At t=25758, the final upper bound is **0.9999840934444716**. Its anchor
maximizer has local IDs 72223 and 242428, corresponding to original global
IDs 72901 and 253644. The hull allowance is less than 3.544e-9.

This is an enclosure of the low-rank model only. A separate first-hitting
landmark argument is needed to bound the difference between Q^t and S_t.

The exploratory builder is `build_lowrank.py`; rerunning it uses the saved
ARPACK vectors and leaves all frozen experiment files untouched. The final
guarded verification is **`certify_lowrank.py`**, which must be run after the
builder. It never alters U, W, lambda, pi, or the saved hull arrays. It checks
the exact-integer hull certificate and replaces the report's floating upper
bounds with explicitly directed nonnegative arithmetic. Its report records
`strict_verification_status: certified` and the verifier's source hash.

For a balanced sparse product with row length d, the verifier bounds the
exact-rational-target defect by the computed defect divided by 1-u, plus
`gamma(ceil(log2 d)+3)` times an upper bound on the positive absolute dot
product, plus an explicit lambda-multiplication allowance. The +3 accounts
for the balanced summation, product, and rational-coefficient encoding. A
1e-280 floor covers accumulated subnormal roundoff and is immaterial here.
All subsequent operations on upper bounds use `nextafter(...,+infinity)`;
all denominators are rounded down. Pair distances include explicit scalar
power, coefficient subtraction/product, matrix-product, and norm-summation
allowances. The independently exact hull proof checks every coordinate by
integer cross multiplication, so its validity is independent of floating
geometric algorithms.
