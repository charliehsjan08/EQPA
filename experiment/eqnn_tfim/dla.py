"""
dla.py - compute the dimension of the Dynamical Lie Algebra (DLA)

    g = span_R < iH_1, ..., iH_K >_Lie

by repeatedly taking commutators with the generators and Gram-Schmidt orthogonalising
(Hilbert-Schmidt inner product <A,B> = Tr(A^dag B)). Right-nested commutators
[H_{k1},[H_{k2},[...,H_{km}]]] span the generated Lie algebra, so commuting every new
element with the generators is enough.

Compares:
  * HEA generators         {Y_i, Z_i, CZ-ring generator}  -> expect su(2^n), dim 4^n - 1
  * Z2-only (unshared)     {X_i, Z_i Z_{i+1}}             -> commutes with P only
  * EQNN shared (ours)     {sum X_i, sum Z_i Z_{i+1}}     -> Z2 x translation x reflection
  * EQNN shared + YY       {sum X_i, sum Z_iZ_{i+1}, sum Y_iY_{i+1}}
and the dimension of the commutant  dim{A : [A,P]=0} = 2 * 4^(n-1)  for Z2 alone.

Run:  python dla.py            (takes ~1-3 minutes, n up to 6)
"""
import itertools
import numpy as np
from tfim import X, Y, Z, I2, site_op, two_site_op


def lie_closure_dim(generators, tol=1e-9, max_dim=None):
    D = generators[0].shape[0]
    basis = []                # orthonormal flattened vectors
    Q = np.zeros((0, D * D), dtype=complex)

    def try_add(M):
        nonlocal Q
        v = M.reshape(-1)
        if Q.shape[0]:
            v = v - Q.conj().T @ (Q @ v)
            v = v - Q.conj().T @ (Q @ v)  # re-orthogonalise for stability
        nv = np.linalg.norm(v)
        if nv > tol:
            v = v / nv
            Q = np.vstack([Q, v[None, :]])
            basis.append(v.reshape(D, D))
            return True
        return False

    queue = []
    for G in generators:
        if try_add(1j * G):
            queue.append(basis[-1])
    while queue:
        A = queue.pop()
        for G in generators:
            C = G @ A - A @ G
            if try_add(C):
                queue.append(basis[-1])
                if max_dim and len(basis) >= max_dim:
                    return len(basis)
    return len(basis)


def generators_hea(n):
    gens = [site_op(Y, i, n) for i in range(n)] + [site_op(Z, i, n) for i in range(n)]
    # CZ = exp(i pi/4 (1 - Z_i - Z_j + Z_i Z_j)) -> its non-trivial generator is Z_i Z_j
    gens += [two_site_op(Z, i, Z, (i + 1) % n, n) for i in range(n)]
    return gens


def generators_z2_unshared(n):
    return [site_op(X, i, n) for i in range(n)] + \
           [two_site_op(Z, i, Z, (i + 1) % n, n) for i in range(n)]


def generators_eqnn(n, use_yy=False):
    gx = sum(site_op(X, i, n) for i in range(n))
    gzz = sum(two_site_op(Z, i, Z, (i + 1) % n, n) for i in range(n))
    gens = [gx, gzz]
    if use_yy:
        gens.append(sum(two_site_op(Y, i, Y, (i + 1) % n, n) for i in range(n)))
    return gens


if __name__ == "__main__":
    import csv, os
    rows = []
    print(f"{'n':>2} {'4^n-1':>7} {'HEA':>6} {'Z2 commutant':>13} {'Z2 unshared':>12} "
          f"{'EQNN':>6} {'EQNN+YY':>8}")
    for n in range(3, 8):
        hea = lie_closure_dim(generators_hea(n)) if n <= 5 else None
        z2u = lie_closure_dim(generators_z2_unshared(n)) if n <= 6 else None
        eq = lie_closure_dim(generators_eqnn(n))
        eqy = lie_closure_dim(generators_eqnn(n, use_yy=True)) if n <= 6 else None
        comm = 2 * 4 ** (n - 1)
        rows.append(dict(n=n, full_su=4 ** n - 1, hea=hea, z2_commutant=comm,
                         z2_unshared=z2u, eqnn=eq, eqnn_yy=eqy))
        f = lambda x: "-" if x is None else str(x)
        print(f"{n:>2} {4**n-1:>7} {f(hea):>6} {comm:>13} {f(z2u):>12} {eq:>6} {f(eqy):>8}",
              flush=True)
    os.makedirs("results", exist_ok=True)
    with open("results/dla_dimensions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved results/dla_dimensions.csv")
