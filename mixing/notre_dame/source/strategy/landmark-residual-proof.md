Let Q denote the exact uniform-column stochastic matrix, and C the landmark
set. Put J = diag(1 outside C), K = J Q J, H = (I-J) Q J. Let

    S_t = p 1^T + sum_l lambda_l^t u_l w_l^T,
    D_t = Q^t - S_t,

where all stored p,u,w,lambda values are interpreted as exact finite binary
numbers. Exact eigenvectors and exact stationarity are not required.

Choose s >= 0, k >= 0 and T=s+k. Suppose every landmark satisfies

    ||D_s e_c||_1 <= delta, c in C,

and a positive-product certificate proves ||K^k||_1 <= epsilon. Define

    r_p = ||Qp-p||_1,
    r_l = ||Qu_l-lambda_l u_l||_1,
    a_l = ||Q^T w_l-lambda_l w_l||_infinity,
    U_l = ||u_l||_1, W_l = ||w_l||_infinity.

Assuming 0 <= |lambda_l| <= 1, certified convenient bounds are

    f = r_p + sum_l |lambda_l|^s r_l W_l,
    g = sum_l |lambda_l|^s U_l a_l,
    M = 1 + ||p||_1 + sum_l |lambda_l|^s U_l W_l.

Then

    ||Q^T - S_T||_1 <= delta + k f + M epsilon + k g.

Here Q^T means the T-th power; the transposes in residual definitions are
ordinary matrix transposes. Use unambiguous notation in implementation.

Proof. Forward propagation gives ||D_{s+h}e_c||_1 <= delta+h*f for every
landmark and 0<=h<=k. The first-hit expansion, including hitting at time zero,
expresses Q^T as a sum of landmark trajectories Q^(T-a)e_c with nonnegative
weights whose sum is at most one, plus Q^s K^k. The same expansion holds for
S_T up to the backward residuals G_t=S_t Q-S_(t+1), each bounded by g in the
induced 1-norm. Their contribution is at most k*g since K is substochastic.
The remaining term D_s K^k has norm at most M*epsilon. The total landmark
error is at most delta+k*f, proving the bound.

No separate Perron-vector accuracy allowance is needed: p may be any stored
vector. Its nonstationarity is already included through r_p, and its mass
only enters ||p||_1 in M. All arithmetic errors in evaluating the displayed
residuals and the landmark delta must be included in those input bounds.

If R bounds ||Q^T-S_T||_1, every pair of columns incurs at most 2R error in
its l1 distance. Therefore a global S_T column-diameter upper bound D gives
alpha_1(Q^T) <= D/2 + R.
