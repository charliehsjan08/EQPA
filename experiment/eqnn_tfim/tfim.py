"""
tfim.py - Transverse-field Ising model (TFIM) dataset with Z2 spin-flip symmetry.

    H(h) = - J * sum_{i} Z_i Z_{i+1}  -  h * sum_i X_i      (periodic: Z_{n} := Z_0)

Symmetry operators (all commute with H, see roadmap/part3_roadmap_and_demo.md, Sec. 3.2):
    P = X_0 X_1 ... X_{n-1}        (global Z2 spin flip / "parity")
    T : |b_0 b_1 ... b_{n-1}>  ->  |b_{n-1} b_0 ... b_{n-2}>   (translation by one site)
    R : |b_0 b_1 ... b_{n-1}>  ->  |b_{n-1} ... b_1 b_0>         (reflection)

Everything here is exact diagonalisation with numpy, so it works for n <= ~12.
Qubit 0 is the MOST significant bit (same convention as PennyLane).
"""
import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def kron_all(ops):
    out = np.array([[1.0 + 0j]])
    for op in ops:
        out = np.kron(out, op)
    return out


def site_op(op, i, n):
    """op acting on qubit i of n."""
    return kron_all([op if k == i else I2 for k in range(n)])


def two_site_op(op_a, i, op_b, j, n):
    return kron_all([op_a if k == i else (op_b if k == j else I2) for k in range(n)])


def tfim_hamiltonian(n, h, J=1.0, periodic=True):
    dim = 2 ** n
    H = np.zeros((dim, dim), dtype=complex)
    n_bonds = n if periodic else n - 1
    for i in range(n_bonds):
        H -= J * two_site_op(Z, i, Z, (i + 1) % n, n)
    for i in range(n):
        H -= h * site_op(X, i, n)
    return H


# ---------------------------------------------------------------- symmetries
def parity_operator(n):
    """P = X^{(x) n}."""
    return kron_all([X] * n)


def _permutation_operator(n, perm):
    """Unitary that sends qubit k -> qubit perm[k]."""
    dim = 2 ** n
    U = np.zeros((dim, dim), dtype=complex)
    for b in range(dim):
        bits = [(b >> (n - 1 - k)) & 1 for k in range(n)]
        new_bits = [0] * n
        for k in range(n):
            new_bits[perm[k]] = bits[k]
        b2 = sum(bit << (n - 1 - k) for k, bit in enumerate(new_bits))
        U[b2, b] = 1.0
    return U


def translation_operator(n):
    return _permutation_operator(n, [(k + 1) % n for k in range(n)])


def reflection_operator(n):
    return _permutation_operator(n, [n - 1 - k for k in range(n)])


# ---------------------------------------------------------------- dataset
def tfim_hamiltonian_sparse(n, h, J=1.0, periodic=True, eps=0.0):
    """Sparse version (fast for n >= 10). Diagonal = -J sum Z_i Z_{i+1} - eps sum Z_i,
    off-diagonal = bit flips. eps is a small longitudinal field that breaks the Z2 symmetry."""
    import scipy.sparse as sp
    dim = 2 ** n
    idx = np.arange(dim)
    bits = (idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1
    z = 1 - 2 * bits
    n_bonds = n if periodic else n - 1
    diag = -J * sum(z[:, i] * z[:, (i + 1) % n] for i in range(n_bonds)) - eps * z.sum(axis=1)
    rows, cols, vals = [idx], [idx], [diag.astype(float)]
    for i in range(n):
        rows.append(idx); cols.append(idx ^ (1 << (n - 1 - i))); vals.append(-h * np.ones(dim))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(dim, dim))


def ground_state(n, h, J=1.0, periodic=True):
    """Lowest eigenvector of H(h). For finite n the ground state is non-degenerate
    (gap ~ h^n in the ordered phase), so it is automatically a P eigenstate."""
    if n >= 10:
        from scipy.sparse.linalg import eigsh
        evals, evecs = eigsh(tfim_hamiltonian_sparse(n, h, J, periodic), k=2, which="SA", tol=1e-10)
        order = np.argsort(evals); evals, evecs = evals[order], evecs[:, order]
    else:
        evals, evecs = np.linalg.eigh(tfim_hamiltonian(n, h, J, periodic))
    psi = evecs[:, 0].astype(complex)
    # fix the global phase so the largest amplitude is real positive (cosmetic)
    k = np.argmax(np.abs(psi))
    psi = psi * np.exp(-1j * np.angle(psi[k]))
    return psi, evals[0], evals[1] - evals[0]


def broken_ground_state(n, h, eps, J=1.0):
    """Ground state of H(h) - eps * sum Z_i: a symmetry-BROKEN ferromagnet for h < 1
    (magnetised up for eps > 0, down for eps < 0). Note P H(eps) P = H(-eps), so
    P |psi(eps)> = |psi(-eps)> up to a phase."""
    from scipy.sparse.linalg import eigsh
    evals, evecs = eigsh(tfim_hamiltonian_sparse(n, h, J, True, eps), k=1, which="SA", tol=1e-12)
    psi = evecs[:, 0].astype(complex)
    k = np.argmax(np.abs(psi))
    return psi * np.exp(-1j * np.angle(psi[k]))


def make_dataset(n, hs, J=1.0, h_c=1.0):
    """Return (states, labels): label +1 = ordered/ferromagnetic (h < h_c),
    label -1 = disordered/paramagnetic (h > h_c)."""
    states = np.array([ground_state(n, h, J)[0] for h in hs])
    labels = np.where(np.asarray(hs) < h_c, 1.0, -1.0)
    return states, labels


def check_dataset_symmetry(n=6, hs=(0.3, 0.9, 1.1, 1.7), verbose=True):
    """Numerically verify the derivation in Part 3:
       [H,P]=[H,T]=[H,R]=0 and P|psi0> = +|psi0>, T|psi0> = |psi0>."""
    P, T, R = parity_operator(n), translation_operator(n), reflection_operator(n)
    rows = []
    for h in hs:
        H = tfim_hamiltonian(n, h)
        psi, e0, gap = ground_state(n, h)
        rows.append(dict(
            h=h,
            comm_HP=np.linalg.norm(H @ P - P @ H),
            comm_HT=np.linalg.norm(H @ T - T @ H),
            comm_HR=np.linalg.norm(H @ R - R @ H),
            parity=np.real(np.vdot(psi, P @ psi)),
            momentum_overlap=np.real(np.vdot(psi, T @ psi)),
            gap=gap,
        ))
    if verbose:
        print(f"n = {n}")
        print(f"{'h':>5} {'||[H,P]||':>10} {'||[H,T]||':>10} {'||[H,R]||':>10} "
              f"{'<P>':>7} {'<T>':>7} {'gap':>10}")
        for r in rows:
            print(f"{r['h']:5.2f} {r['comm_HP']:10.2e} {r['comm_HT']:10.2e} {r['comm_HR']:10.2e} "
                  f"{r['parity']:7.3f} {r['momentum_overlap']:7.3f} {r['gap']:10.3e}")
    return rows


if __name__ == "__main__":
    check_dataset_symmetry()
