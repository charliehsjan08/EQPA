"""
circuits.py - the two models we compare.

1) EQNN  (Z2 x translation x reflection equivariant, parameter-shared)
   One layer  l = 1..L :
       U_l(theta_l, phi_l, gamma_l) =  exp(-i theta_l/2 * sum_i X_i)
                                     * exp(-i gamma_l/2 * sum_i Y_i Y_{i+1})   (optional)
                                     * exp(-i phi_l/2  * sum_i Z_i Z_{i+1})
   implemented as
       prod_i IsingZZ(phi_l)[i,i+1]  ->  prod_i IsingYY(gamma_l)[i,i+1]  ->  prod_i RX(theta_l)[i]
   Every gate inside one product commutes with the others, so the product is EXACTLY the
   exponential of the summed generator (no Trotter error). Parameter sharing (same angle on
   every site / bond in a layer) is what makes U commute with translation T and reflection R.
   Each generator (X_i, Z_iZ_j, Y_iY_j) commutes with P = X^{(x)n}, which gives Z2 equivariance
   even without sharing.

2) HEA (hardware-efficient ansatz, no symmetry)
       per layer: RY(a_{l,i}) RZ(b_{l,i}) on every qubit, then a ring of CZ gates.

Readout observable (G-invariant):  O = (1/n) sum_i Z_i Z_{i+1}
For gradient-variance experiments we use the local O = Z_0 Z_1 for BOTH models.
"""
import pennylane as qml
from pennylane import numpy as pnp


# ---------------------------------------------------------------- EQNN
def eqnn_layer(theta, phi, n, gamma=None):
    for i in range(n):
        qml.IsingZZ(phi, wires=[i, (i + 1) % n])
    if gamma is not None:
        for i in range(n):
            qml.IsingYY(gamma, wires=[i, (i + 1) % n])
    for i in range(n):
        qml.RX(theta, wires=i)


def eqnn_ansatz(params, n, use_yy=False):
    """params shape (L, 2) or (L, 3) = [theta, phi, (gamma)] per layer."""
    for l in range(params.shape[0]):
        gamma = params[l, 2] if use_yy else None
        eqnn_layer(params[l, 0], params[l, 1], n, gamma)


def eqnn_unshared_ansatz(params, n):
    """Same gate set but INDEPENDENT angles per site/bond: Z2-equivariant only.
    params shape (L, 2, n)."""
    for l in range(params.shape[0]):
        for i in range(n):
            qml.IsingZZ(params[l, 1, i], wires=[i, (i + 1) % n])
        for i in range(n):
            qml.RX(params[l, 0, i], wires=i)


# ---------------------------------------------------------------- HEA
def hea_ansatz(params, n):
    """params shape (L, n, 2)."""
    for l in range(params.shape[0]):
        for i in range(n):
            qml.RY(params[l, i, 0], wires=i)
            qml.RZ(params[l, i, 1], wires=i)
        for i in range(n):
            qml.CZ(wires=[i, (i + 1) % n])


# ---------------------------------------------------------------- observables
def zz_average(n):
    return qml.Hamiltonian([1.0 / n] * n, [qml.Z(i) @ qml.Z((i + 1) % n) for i in range(n)])


def local_zz():
    return qml.Z(0) @ qml.Z(1)


def n_params(model, n, L, use_yy=False):
    return {"eqnn": L * (3 if use_yy else 2), "eqnn_unshared": 2 * L * n, "hea": 2 * L * n}[model]
