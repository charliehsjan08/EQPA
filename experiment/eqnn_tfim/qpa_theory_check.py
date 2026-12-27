"""
qpa_theory_check.py - sanity checks for notes/part4_qpa_update_equations.md

1. DLA dimension of the QPA ansatz  [prod CNOT_{i,i+1} prod RY_j]^L  (fixed CNOT chain)
   and of the proposed Z2 free-fermion EQNN  {X_j, Z_j Z_{j+1}}  (open chain).
2. Gradient variance of the QPA theta-gradient
       dL/dtheta_k = d/dtheta_k <psi(theta)| S |psi(theta)>,   S = diag(s)
   (the "effective observable" form derived in Sec. 4.2.4, eq. 4.6) for two kinds of sensitivity
   vectors s:  "white" (i.i.d. Gaussian over basis states) and "low-degree"
   ("nnZZ": s_i = eigenvalue of one nearest-neighbour Z_j Z_{j+1}, a low-degree Walsh mode).
   Also reports the per-shot SNR  Var_theta[grad] / Var_shot[single-shot estimator].

No LLM is involved: this only checks the closed-form predictions of Sec. 4.4.
Run:  python qpa_theory_check.py      (about three minutes)
"""
import numpy as np
from dla import lie_closure_dim
from tfim import X, Y, Z, site_op, two_site_op

rng = np.random.default_rng(0)


# ---------------------------------------------------------------- 1. DLA ----
def cnot_chain(n):
    dim = 2 ** n
    U = np.eye(dim, dtype=complex)
    for i in range(n - 1):  # CNOT_{i,i+1}, applied in order i = 0..n-2
        P0 = np.diag([1, 0]).astype(complex)
        P1 = np.diag([0, 1]).astype(complex)
        C = site_op(P0, i, n) + site_op(P1, i, n) @ site_op(X, i + 1, n)
        U = C @ U
    return U


def generators_qpa(n, L):
    """U = (V R_L)...(V R_1). Moving every V to the left gives effective generators
    V^t Y_j V^-t, t = 0..L-1 (conjugation of the RY generators)."""
    V = cnot_chain(n)
    gens, Vt = [], np.eye(2 ** n, dtype=complex)
    for _ in range(L):
        gens += [Vt @ site_op(Y, j, n) @ Vt.conj().T for j in range(n)]
        Vt = V @ Vt
    return gens


def generators_z2_open(n):
    return [site_op(X, j, n) for j in range(n)] + \
           [two_site_op(Z, j, Z, j + 1, n) for j in range(n - 1)]


# ------------------------------------------------------- 2. statevector ----
def apply_1q(psi, G, j, n):
    psi = psi.reshape([2] * n)
    psi = np.moveaxis(np.tensordot(G, psi, axes=([1], [j])), 0, j)
    return psi.reshape(-1)


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rx(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def bits(n):
    idx = np.arange(2 ** n)
    return ((idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1)  # qubit 0 = MSB


def zz_diag(n, j):
    b = bits(n)
    return 1 - 2 * (b[:, j] ^ b[:, j + 1])  # eigenvalue of Z_j Z_{j+1}


def cnot_perm(n):
    """basis permutation of the CNOT chain (as an index array)."""
    b = bits(n).copy()
    for i in range(n - 1):
        b[:, i + 1] ^= b[:, i]
    w = (b * (1 << (n - 1 - np.arange(n)))).sum(1)
    return w  # |x> -> |w[x]>


def qpa_state(theta, n, L, perm):
    psi = np.zeros(2 ** n, dtype=complex); psi[0] = 1
    th = theta.reshape(L, n)
    for l in range(L):
        for j in range(n):
            psi = apply_1q(psi, ry(th[l, j]), j, n)
        new = np.zeros_like(psi); new[perm] = psi; psi = new
    return psi


def eqnn_state(theta, n, L, zz):
    psi = np.ones(2 ** n, dtype=complex) / np.sqrt(2 ** n)  # |+>^n, P-even
    th = theta.reshape(L, 2 * n - 1)
    for l in range(L):
        for j in range(n - 1):  # RZZ(t) = exp(-i t ZZ/2), diagonal
            psi = psi * np.exp(-1j * th[l, j] * zz[j] / 2)
        for j in range(n):
            psi = apply_1q(psi, rx(th[l, n - 1 + j]), j, n)
    return psi


def grad_and_shot(state_fn, n_par, s, k, samples):
    g, shot = [], []
    for _ in range(samples):
        th = rng.uniform(0, 2 * np.pi, n_par)
        tp, tm = th.copy(), th.copy(); tp[k] += np.pi / 2; tm[k] -= np.pi / 2
        ep = s @ np.abs(state_fn(tp)) ** 2
        em = s @ np.abs(state_fn(tm)) ** 2
        g.append(0.5 * (ep - em))
        p = np.abs(state_fn(th)) ** 2
        shot.append(p @ s ** 2 - (p @ s) ** 2)  # single-shot variance of s_outcome
    return np.var(g), np.mean(shot)


def sensitivity(n, kind):
    if kind == "white":
        s = rng.standard_normal(2 ** n)
    else:  # low-degree: random combination of nearest-neighbour ZZ parities
        s = sum(rng.standard_normal() * zz_diag(n, j) for j in range(n - 1)).astype(float)
    return s / np.linalg.norm(s)  # fixed ||s|| = 1 so the N-dependence is visible


if __name__ == "__main__":
    print("== DLA dimensions ==")
    print(f"{'N':>2} {'so(2^N)':>8} {'QPA RY+CNOT':>12} {'so(2N)':>7} {'Z2-FF EQNN':>11}")
    for n in range(2, 6):
        dq = lie_closure_dim(generators_qpa(n, L=max(n, 4)))
        dz = lie_closure_dim(generators_z2_open(n))
        print(f"{n:>2} {2**(n-1)*(2**n-1):>8} {dq:>12} {n*(2*n-1):>7} {dz:>11}", flush=True)

    print("\n== theta-gradient variance, ||s||=1, L=2N, 300 samples ==")
    print("white = i.i.d. Gaussian s;  nnZZ = s proportional to Z_j Z_{j+1} (middle pair)")
    print(f"{'N':>2} {'s':>6} {'model':>5} {'Var[grad]':>10} {'Var_shot':>10} {'SNR/shot':>10} {'2^-N':>9}")
    for n in [4, 6, 8, 10, 12]:
        L = 2 * n
        perm, zz = cnot_perm(n), [zz_diag(n, j) for j in range(n - 1)]
        for kind in ["white", "nnZZ"]:
            if kind == "white":
                s = sensitivity(n, "white")
            else:
                s = zz[n // 2 - 1].astype(float); s /= np.linalg.norm(s)
            vq, sq = grad_and_shot(lambda t: qpa_state(t, n, L, perm), n * L, s, k=n * L // 2, samples=300)
            ve, se = grad_and_shot(lambda t: eqnn_state(t, n, L, zz), (2 * n - 1) * L, s,
                                   k=(2 * n - 1) * L // 2, samples=300)
            for name, v, sh in [("QPA", vq, sq), ("EQNN", ve, se)]:
                print(f"{n:>2} {kind:>6} {name:>5} {v:10.3e} {sh:10.3e} {v/sh:10.3e} {2.0**-n:9.2e}", flush=True)
