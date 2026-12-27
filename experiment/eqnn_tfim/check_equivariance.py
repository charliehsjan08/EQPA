"""
check_equivariance.py - unit tests for the symmetry claims.

1) For random parameters, the EQNN unitary commutes with P, T and R:
       ||[U(theta), P]|| = ||[U, T]|| = ||[U, R]|| = 0   (to machine precision)
   The unshared Z2 circuit commutes with P but NOT with T, R.
   The HEA commutes with none of them.
2) Model invariance: f(G rho G^dag) = f(rho) for the EQNN classifier with O = (1/n) sum Z_i Z_{i+1}.
3) Haar check of the Part 1 formula:
       Var_U [ Tr(U rho U^dag O) ] = (Tr O^2 - (Tr O)^2/d)(Tr rho^2 - 1/d)/(d^2 - 1)
   which equals 1/(d+1) for a pure state and a Pauli O.

Run:  python check_equivariance.py
"""
import numpy as np
import pennylane as qml
from scipy.stats import unitary_group
from circuits import eqnn_ansatz, eqnn_unshared_ansatz, hea_ansatz
from tfim import parity_operator, translation_operator, reflection_operator, ground_state, \
    two_site_op, Z

rng = np.random.default_rng(0)


def unitary_of(fn, n):
    return qml.matrix(fn, wire_order=list(range(n)))()


def comm_norm(A, B):
    return np.linalg.norm(A @ B - B @ A)


def test_commutation(n=5, L=3):
    P, T, R = parity_operator(n), translation_operator(n), reflection_operator(n)
    th = rng.uniform(0, 2 * np.pi, (L, 2))
    th_u = rng.uniform(0, 2 * np.pi, (L, 2, n))
    th_h = rng.uniform(0, 2 * np.pi, (L, n, 2))
    U_eq = unitary_of(lambda: eqnn_ansatz(th, n), n)
    U_un = unitary_of(lambda: eqnn_unshared_ansatz(th_u, n), n)
    U_he = unitary_of(lambda: hea_ansatz(th_h, n), n)
    print(f"[1] commutators, n={n}, L={L}")
    print(f"{'model':>14} {'||[U,P]||':>11} {'||[U,T]||':>11} {'||[U,R]||':>11}")
    for name, U in [("EQNN shared", U_eq), ("Z2 unshared", U_un), ("HEA", U_he)]:
        print(f"{name:>14} {comm_norm(U,P):11.2e} {comm_norm(U,T):11.2e} {comm_norm(U,R):11.2e}")


def test_invariance(n=6, L=3):
    P, T = parity_operator(n), translation_operator(n)
    th = rng.uniform(0, 2 * np.pi, (L, 2))
    U = unitary_of(lambda: eqnn_ansatz(th, n), n)
    O = sum(two_site_op(Z, i, Z, (i + 1) % n, n) for i in range(n)) / n
    # a NON-symmetric input state, to make the test non-trivial
    psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    psi /= np.linalg.norm(psi)
    f = lambda v: np.real(np.vdot(U @ v, O @ (U @ v)))
    print(f"\n[2] invariance f(G psi) - f(psi) on a random state, n={n}")
    print(f"   G = P : {abs(f(P @ psi) - f(psi)):.2e}")
    print(f"   G = T : {abs(f(T @ psi) - f(psi)):.2e}")


def test_haar_formula(n=4, samples=4000):
    d = 2 ** n
    psi = np.zeros(d, complex); psi[0] = 1
    O = two_site_op(Z, 0, Z, 1, n)
    vals = []
    for _ in range(samples):
        U = unitary_group.rvs(d, random_state=rng)
        v = U @ psi
        vals.append(np.real(np.vdot(v, O @ v)))
    print(f"\n[3] Haar check, n={n}: sample Var = {np.var(vals):.4e},  theory 1/(d+1) = {1/(d+1):.4e}")


if __name__ == "__main__":
    test_commutation()
    test_invariance()
    test_haar_formula()
