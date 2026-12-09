# Certified integer mixing time for the 4 by 4 Ising torus

The model has 16 spins, the 32 undirected nearest-neighbor torus edges,
inverse temperature **9/20**, external field **1/4**, and one random-scan
heat-bath update per matrix multiplication. Bit zero denotes spin minus one.
The transition matrix is column stochastic.

**Result: the mixing time in the paper's definition is exactly 631 updates.**

The certificate has two parts:

- At time 630, the total-variation distance between the columns starting from
  all-minus and all-plus is at least **0.5002354731**.
- At time 631, an upper bound applying to **every pair of columns** is below
  **0.499916**.

The second assertion does not assume the extreme configurations maximize
total variation, and does not assume that a partial eigensolver found all
large eigenvalues. Numerical eigenpairs are used only as a convenient
finite-rank approximation whose residual is explicitly bounded.

## Why this is the paper's coefficient

The Gibbs vector pi has strictly positive entries. Every zero-sum direction
can therefore be scaled to a displacement from pi to another stochastic
vector. The paper's relative contraction coefficient consequently equals
the Dobrushin coefficient:

    alpha_1(A^t) = max_{x,y} ||A^t(:,x)-A^t(:,y)||_1 / 2.

One lower bound above and one all-pair upper bound at consecutive integer
times establish the integer mixing time because this coefficient cannot
increase with t.

## Symmetric matrix and trace certificate

Let D=diag(pi) and S=D^(-1/2) A D^(1/2). Detailed balance makes S symmetric.
Heat-bath dynamics is an average of conditional-expectation projections,
so 0 <= S <= I. Off-diagonal entries for a flip are sqrt(p(1-p))/16,
where p is the conditional probability of making the flip.

The 4 by 4 torus is the four-dimensional cube: use the two-bit Gray code
0,1,3,2 for each torus coordinate. Cube coordinate permutations and bit
translations generate its 384 automorphisms. Their action on the 65,536
spin configurations has 402 orbits. For one representative e_r per orbit,

    tr(S^200) = sum_r orbit_size(r) ||S^100 e_r||_2^2.

This computes the trace from 402 sparse propagations, without a dense
65,536 by 65,536 matrix. The numerical value is 1.8021274711954813.
An outward upper bound, including matrix-construction and arithmetic
errors, is 1.8021275106178016.

## A posteriori finite-rank upper bound

Let Q contain the 24 stored approximate eigenvectors, compensated and
reorthogonalized. Write Qhat for their mathematical polar orthogonalization,
P=Qhat Qhat*, and Theta for the diagonal matrix of their Rayleigh quotients.
The calculation bounds

    ||S Qhat - Qhat Theta||_F <= epsilon = 4.253e-14,
    ||Qhat-Q||_F <= 1.394e-15.

The bounds include the finite coefficient-table error, sparse product
rounding, and the deviation of Q*Q from I.

Pinching S into the subspaces P and I-P gives

    T = P S P + (I-P) S (I-P),
    ||S-T||_2 <= epsilon.

Both S and T are positive contractions. Consequently

    ||S^t-T^t||_2 <= t epsilon.

Set B=Qhat* S Qhat and C=(I-P)S(I-P). Then
||B-Theta||_2 <= epsilon. Convexity of the Schatten 200 norm under pinching
gives

    tr(C^200) <= tr(S^200) - tr(B^200)
              <= trace_upper - sum_j max(theta_j-epsilon,0)^200.

The last expression is below 0.000034368. In particular,
||C||_2 <= **0.949907**. This step bounds every omitted mode, including
ones the eigensolver might have missed. Together these facts imply

    ||S^t - Qhat Theta^t Qhat*||_2
      <= 0.949907^t + 2 t epsilon (1+epsilon)^t.

The implementation also adds the tiny error from replacing Qhat by Q.
For any symmetric error E, conjugation back to the stochastic matrix gives
the conservative all-pair bound

    max_{x,y} ||D^(1/2) E D^(-1/2)(e_x-e_y)||_1/2
      <= ||E||_2 / sqrt(min(pi)).

The rank-24 contribution itself has the directly computable upper bound

    (1/2) sum_j |theta_j|^t
      range_x[Q(x,j)/sqrt(pi(x))]
      sum_y |Q(y,j)| sqrt(pi(y)).

At t=631 this rank contribution is below 0.49960594. The spectral residual,
orthogonalization, construction, and rounding allowances increase the
upper bound to less than **0.499916**, still strictly below one half.

The interval check gives min(pi)>3e-14 and validates the deliberately
generous construction bound ||S_exact-S_stored||_2<3e-15. The matrix
coefficient functions take only ten local-field values, so all of them can
be checked with 80-digit outward interval arithmetic. The diagonal errors
are then bounded by positive sums over these finite tables.
The extra 1e-10 trace allowance also covers evaluating and subtracting the
Ritz trace powers. The final 1e-9 allowance covers using the stored Gibbs
vector in the rank amplitudes (its validated relative error is below
2.276e-15), together with the final scalar arithmetic.

## Lower bound

Propagate z=e_all-minus-e_all-plus for 630 steps. Its computed half l1 norm
is 0.5002354732121133. A conservative 1e-10 allowance covers transition
coefficient errors, all sparse products, and the final norm. The lower
bound 0.5002354731121132 exceeds one half.

## Reproduction

Use the Python environment with NumPy, SciPy, and mpmath, for example
`python`.
The single command `python verify_all.py` rebuilds every input and checks
both bounds, then writes the combined `mixing_certificate.json`. A fresh
run of this complete verifier passed. It runs these components in order,
with one BLAS thread:

1. `spectral_probe.py` constructs the matrices, Gibbs vector, and 24 Ritz modes.
2. `trace_certificate.py` constructs the spatial orbits and positive trace.
3. `rounding_validation.py` validates coefficients and the time-630 lower bound.
4. `certificate_report.py` calculates the time-631 all-pair upper bound.

`crossing_probe.py` is exploratory and is not required by the certificate.
The two final JSON reports are `rounding_validation.json` and
`certificate_report.json`. Matrices shared with the experiments are
`A_ising4.npz`, `S_ising4.npz`, and `stationary.npy`.

This is a floating-point certificate with explicit conservative error
budgets and interval validation of the transcendental input coefficients;
it is not a symbolic evaluation of the full transition-matrix powers.
