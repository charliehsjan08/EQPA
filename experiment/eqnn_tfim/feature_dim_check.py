"""
feature_dim_check.py - numerical "feature dimension" of the QPA ansatz and the E1 EQNN.

Feature dimension = rank of the Jacobian d p / d theta at a random theta, i.e. the number
of independent directions the probability vector p(theta) in R^(2^N) can move.
Compared with the bounds in notes/part4_eqnn_explained.md:
    QPA : min(N L, 2^N - 1)
    E1  : min((2N-1) L, N(N-2), 2^(N-1) - 1)      (N >= 3)
Run:  python feature_dim_check.py
"""
import numpy as np
import qpa_theory_check as q

rng = np.random.default_rng(5)


def jac_rank(fn, npar, h=1e-6):
    th = rng.uniform(0, 2 * np.pi, npar)
    J = np.array([(np.abs(fn(th + h * e)) ** 2 - np.abs(fn(th - h * e)) ** 2) / (2 * h)
                  for e in np.eye(npar)]).T
    s = np.linalg.svd(J, compute_uv=False)
    return int((s > 1e-6 * s[0]).sum())


if __name__ == "__main__":
    L = 8
    print(f"{'N':>2} {'QPA rank':>9} {'QPA bound':>10} {'E1 rank':>8} {'N(N-2)':>7} {'2^(N-1)-1':>10}")
    for n in range(2, 9):
        perm, zz = q.cnot_perm(n), [q.zz_diag(n, j) for j in range(n - 1)]
        rq = jac_rank(lambda t: q.qpa_state(t, n, L, perm), n * L)
        re = jac_rank(lambda t: q.eqnn_state(t, n, L, zz), (2 * n - 1) * L)
        print(f"{n:>2} {rq:>9} {min(n*L, 2**n-1):>10} {re:>8} {n*(n-2):>7} {2**(n-1)-1:>10}")
