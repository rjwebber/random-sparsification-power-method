# Independent audit of the first-hit low-rank error bound

Let Q be an exact nonnegative column-stochastic matrix. Let P_C select the
core rows, K=(I-P_C)Q, and H=P_C Q. Thus K is substochastic and H has nonzero
rows only in C. Write S_s=pi 1^T + sum_i lambda_i^s U_i W_i^T, with exact
model parameters and |lambda_i|<=1. Assume t0=T-k>=0. Every norm below is
an induced column l1 norm, except explicit vector l1/sup norms.

Define delta=max_{c in C} ||(Q^t0-S_t0)e_c||_1 and epsilon=||K^k||_1.
The proposed certificate is valid:

    ||Q^T-S_T||_1 <= delta + k rho_pi
      + k sum_i rho_Ri ||W_i||_infty |lambda_i|^t0
      + (1+||S_t0||_1) epsilon
      + k sum_i ||U_i||_1 rho_Li |lambda_i|^t0.

Here rho_pi=||Q pi-pi||_1, rho_Ri=||Q U_i-lambda_i U_i||_1, and
rho_Li=||Q^T W_i-lambda_i W_i||_infty. Pi need not be exactly normalized
or exactly stationary: the right defect accounts for it. The stationary
term contributes no left defect, because 1^T Q=1^T exactly.

## Proof

The right recurrence Q S_s-S_(s+1) gives, for 0<=r<=k,

    max_{c in C} ||(Q^(t0+r)-S_(t0+r))e_c||_1
      <= delta + r [rho_pi + sum_i rho_Ri ||W_i||_infty |lambda_i|^t0].

The exact first-hit identity is

    Q^T = Q^t0 K^k + sum_(h=1)^k Q^(T-h) H K^(h-1).

For S, the same expansion has the additional exact correction

    S_T = S_t0 K^k + sum_(h=1)^k S_(T-h) H K^(h-1)
          + sum_(h=0)^(k-1) [S_(T-h)-S_(T-h-1)Q] K^h.

For each initial column separately, the total mass of all first-hit kernels
H K^(h-1) is at most one. Applying the core error bound to their nonnegative
columns therefore costs at most delta plus k times the right defect.
Do not replace this argument by summing the induced norms of those kernels;
that looser sum can exceed one.

The no-hit term has norm at most (1+||S_t0||_1)epsilon. Each left correction
has norm at most sum_i ||U_i||_1 rho_Li |lambda_i|^t0, because ||K^h||_1<=1.
Adding these terms proves the claim.

The right-defect coefficient can be reduced from k to k-1, since a first
hit at time h>=1 leaves at most k-1 steps after t0. The stated k coefficient
is simpler and valid. Finite geometric sums can also improve both defect
terms, but are unnecessary if the reported margin already closes.

## The actual implementation uses K=JQJ

The survival certificate uses J=I-P_C and K=JQJ, which kills both rows and
columns in C. Do not assert Q=K+H with H core-row supported for this K.
Instead put H=P_C QJ, so QJ=K+H, and apply the first-hit argument only to
initial states outside C:

    Q^T J = Q^t0 K^k + sum_(h=1)^k Q^(T-h) H K^(h-1).

For S, multiply its target by J and insert an extra J after each left
defect:

    S_T J = S_t0 K^k + sum_(h=1)^k S_(T-h) H K^(h-1)
          + sum_(h=0)^(k-1) [S_(T-h)-S_(T-h-1)Q] J K^h.

Since ||J||_1<=1, the same bounds apply. Initial states in C are handled
directly by the core-propagation bound at r=k, costing at most delta plus
k times the right defect. Thus the original stated global inequality
remains valid with exactly the same constants and the certified epsilon
for JQJ. The k coefficient, rather than k-1, is appropriate for this case.

## Independent checks

verify_hitting_lowrank_bound.py uses only exact Fraction arithmetic on
four- and five-state chains with a two-class slow mode. All eight fixtures
(four/five states, exact/perturbed model, rows-only/rows-and-columns killing)
pass. It checks both
first-hit identities, exact hit-mass conservation, propagation of the core
error, and the final inequality. Deliberately perturbed stationary/right/
left model parameters ensure that all three defect terms are exercised.
