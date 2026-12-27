"""
bp_variance.py - barren-plateau test for the QPA and EQPA circuits.

Circuits (identical to the training code):
  QPA  : |0>^n, then L x [RY on every qubit -> CNOT ladder (0,1),(1,2),...,(n-2,n-1)]
         (authors' qpa_lora.py, QLayer).               n*L angles
  EQPA : |+>^n, then L x [RZZ on bonds (0,1)..(n-2,n-1) -> RX on every qubit]
         (eqpa_lora.py, ansatz "E1"; same circuit in v1 and v2).   (2n-1)*L angles
The circuit is only the parameter generator; MLP sharing (v2) acts on the
circuit output and does not change the circuit gradient below.

Cost: C(theta) = <psi0| U(theta)^dag O U(theta) |psi0>, with a diagonal O.
The QPA/EQPA circuit gradient is exactly of this form with the effective
observable D = sum_i d_i |i><i|, d_i = dLoss/dp_i (report Eq. effobs).
Observables:
  zz   : O = Z_0 Z_1 (local, P-even; inside the EQPA Lie algebra)
  rand : O = D with d_i ~ N(0,1) i.i.d., redrawn for every sample
         (a structureless model of the effective observable)
  readout : C = sum_i r_i x_i with the authors' readout x_i = f(p_i) - mean f
         (tanh/power rescaling with the 2^(n-1) factor), r_i ~ N(0,1) standing in
         for dLoss/dx_i; i.e. D with d_i = (r_i - mean r) f'(p_i)
theta ~ Uniform[0, 2pi) (torchquantum's default init is U(-pi, pi), same law).
Gradients by the adjoint method (exact, statevector, numpy).
We report Var_theta[dC/dtheta_k] averaged over all angles k
(and the variance of the middle-layer angle k=first angle of block L//2).

Run:
  python bp_variance.py --mode n --depths 8,2n   # Var vs n at L=8 (training depth) and L=2n
  python bp_variance.py --mode L --nfix 10       # Var vs L at n=10
  python bp_variance.py --mode check             # finite-difference check only
Writes bp_variance_vs_n_L<depth><tag>.csv / bp_variance_vs_L_n<nfix><tag>.csv into --out
(the csv is rewritten after every point, so a stopped run keeps what it finished).
"""
import argparse, csv, os, time
import numpy as np


# ---------------------------------------------------------------- gates
def _ax(q):            # axis of qubit q in a (B, 2, ..., 2) array; qubit 0 = axis 1
    return q + 1


def apply_1q(psi, q, M):
    """M: (B, 2, 2) per-sample 2x2 matrix, acting on qubit q."""
    psi = np.moveaxis(psi, _ax(q), -1)
    psi = np.einsum("b...j,bij->b...i", psi, M)
    return np.moveaxis(psi, -1, _ax(q))


def ry_mat(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2).astype(np.complex128)


def rx_mat(t):
    c, s = np.cos(t / 2), -1j * np.sin(t / 2)
    return np.stack([np.stack([c, s], -1), np.stack([s, c], -1)], -2)


Y = np.array([[0, -1j], [1j, 0]])
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)


def apply_fixed_1q(psi, q, M):
    psi = np.moveaxis(psi, _ax(q), -1)
    psi = psi @ M.T
    return np.moveaxis(psi, -1, _ax(q))


def cnot(psi, c, t):
    psi = psi.copy()
    idx = [slice(None)] * psi.ndim
    idx[_ax(c)] = 1
    sub = psi[tuple(idx)]
    ta = _ax(t) - (1 if _ax(t) > _ax(c) else 0)
    psi[tuple(idx)] = np.flip(sub, axis=ta)
    return psi


def zz_sign(n, a, b):
    """diagonal of Z_a Z_b as a (2,)*n array."""
    sa = np.array([1, -1]).reshape([2 if k == a else 1 for k in range(n)])
    sb = np.array([1, -1]).reshape([2 if k == b else 1 for k in range(n)])
    return np.broadcast_to(sa * sb, (2,) * n)


def apply_rzz(psi, n, a, b, t):
    ph = np.exp(-0.5j * t.reshape((-1,) + (1,) * n) * zz_sign(n, a, b)[None])
    return psi * ph


# ---------------------------------------------------------------- circuits
def gate_list(model, n, L):
    """list of (kind, wires, param_index or None)."""
    g, k = [], 0
    for _ in range(L):
        if model == "qpa":
            for q in range(n):
                g.append(("ry", (q,), k)); k += 1
            for q in range(n - 1):
                g.append(("cnot", (q, q + 1), None))
        else:
            for q in range(n - 1):
                g.append(("rzz", (q, q + 1), k)); k += 1
            for q in range(n):
                g.append(("rx", (q,), k)); k += 1
    return g, k


def apply_gate(psi, n, gate, theta, inverse=False):
    kind, w, k = gate
    if kind == "cnot":
        return cnot(psi, *w)
    t = -theta[:, k] if inverse else theta[:, k]
    if kind == "ry":
        return apply_1q(psi, w[0], ry_mat(t))
    if kind == "rx":
        return apply_1q(psi, w[0], rx_mat(t))
    return apply_rzz(psi, n, w[0], w[1], t)


def generator_times(psi, n, gate):
    """G psi, where the gate is exp(-i theta G / 2)."""
    kind, w, _ = gate
    if kind == "ry":
        return apply_fixed_1q(psi, w[0], Y)
    if kind == "rx":
        return apply_fixed_1q(psi, w[0], X)
    return psi * zz_sign(n, *w)[None]


def grads(model, n, L, obs_diag, theta):
    """adjoint-method gradient dC/dtheta, shape (B, n_params)."""
    B = theta.shape[0]
    gl, P = gate_list(model, n, L)
    psi = np.zeros((B,) + (2,) * n, dtype=np.complex128)
    if model == "qpa":
        psi[(slice(None),) + (0,) * n] = 1.0
    else:
        psi[:] = 2 ** (-n / 2)
    for g in gl:
        psi = apply_gate(psi, n, g, theta)
    if callable(obs_diag):           # state-dependent weights (readout observable)
        obs_diag = obs_diag(psi)
    lam = psi * obs_diag
    out = np.zeros((B, P))
    for g in reversed(gl):
        if g[2] is not None:
            Gpsi = generator_times(psi, n, g)
            out[:, g[2]] = np.imag(np.sum(np.conj(lam) * Gpsi, axis=tuple(range(1, n + 1))))
        psi = apply_gate(psi, n, g, theta, inverse=True)
        lam = apply_gate(lam, n, g, theta, inverse=True)
    return out


def readout_weights(n, r):
    """Authors' QPA/EQPA readout: x_i = f(p_i) - mean_j f(p_j),
    f(p) = (beta*tanh(gamma*2^(n-1)*p))^alpha, beta=0.6, gamma=0.1, alpha=0.15
    (qpa_lora.py QLayer.forward). For C = sum_i r_i x_i the gradient is
    sum_i w_i dp_i/dtheta with w_i = (r_i - mean r) f'(p_i)."""
    beta, gamma, alpha, c = 0.60, 0.1, 0.15, 2.0 ** (n - 1)
    rc = r - r.mean(axis=tuple(range(1, n + 1)), keepdims=True)

    def w(psi):
        p = np.abs(psi) ** 2
        t = np.tanh(gamma * c * p)
        t = np.maximum(t, 1e-300)
        fp = alpha * (beta * t) ** (alpha - 1) * beta * gamma * c / np.cosh(gamma * c * p) ** 2
        return rc * fp
    return w


def observable(kind, n, B, rng):
    if kind == "readout":
        return readout_weights(n, rng.standard_normal((B,) + (2,) * n))
    if kind == "zz":
        return np.broadcast_to(zz_sign(n, 0, 1)[None], (B,) + (2,) * n).astype(float)
    return rng.standard_normal((B,) + (2,) * n)


def measure(model, n, L, obs, samples, rng, batch):
    gl, P = gate_list(model, n, L)
    G = []
    for s in range(0, samples, batch):
        b = min(batch, samples - s)
        th = rng.uniform(0, 2 * np.pi, (b, P))
        G.append(grads(model, n, L, observable(obs, n, b, rng), th))
    G = np.concatenate(G)
    var_k = G.var(axis=0, ddof=1)
    k_mid = (L // 2) * (n if model == "qpa" else 2 * n - 1)
    return dict(model=model, obs=obs, n=n, L=L, n_params=P, samples=samples,
                var_mean=float(var_k.mean()), var_mid=float(var_k[k_mid]),
                var_min=float(var_k.min()), var_max=float(var_k.max()),
                mean_abs_grad=float(np.abs(G).mean()),
                median_abs_grad=float(np.median(np.abs(G))))


def check_fd(rng):
    """finite-difference check of the adjoint gradient."""
    for model in ["qpa", "eqpa"]:
        n, L = 4, 3
        _, P = gate_list(model, n, L)
        th = rng.uniform(0, 2 * np.pi, (1, P))
        O = observable("rand", n, 1, rng)
        g = grads(model, n, L, O, th)[0]

        def C(t):
            gl, _ = gate_list(model, n, L)
            psi = np.zeros((1,) + (2,) * n, dtype=np.complex128)
            if model == "qpa":
                psi[(0,) + (0,) * n] = 1
            else:
                psi[:] = 2 ** (-n / 2)
            for gg in gl:
                psi = apply_gate(psi, n, gg, t)
            return float(np.sum(np.abs(psi) ** 2 * O))
        e = 1e-6
        fd = np.array([(C(th + e * np.eye(P)[k]) - C(th - e * np.eye(P)[k])) / (2 * e) for k in range(P)])
        print(f"FD check {model}: max |adjoint - FD| = {np.abs(fd - g).max():.2e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["n", "L", "all", "check"])
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--nmin", type=int, default=2)
    ap.add_argument("--nmax", type=int, default=14)
    ap.add_argument("--nfix", type=int, default=10)
    ap.add_argument("--Ls", default="1,2,4,8,16,32,64,128")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--depths", default="8,2n", help="depths for --mode n: integers or 2n")
    ap.add_argument("--obs", default="zz,rand,readout")
    ap.add_argument("--tag", default="", help="suffix for the csv names")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    check_fd(rng)
    if a.mode == "check":
        return

    def batch_for(n):
        return max(1, min(a.samples, int(2 ** 22 // 2 ** n)))   # <= ~64 MB per state

    def run(rows, path, model, obs, n, L):
        t0 = time.time()
        r = measure(model, n, L, obs, a.samples, rng, batch_for(n))
        rows.append(r)
        print(f"{model:4s} {obs:4s} n={n:2d} L={L:3d} P={r['n_params']:5d}  "
              f"Var_mean={r['var_mean']:.3e}  Var_mid={r['var_mid']:.3e}  ({time.time()-t0:.1f}s)", flush=True)
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    obs_list = a.obs.split(",")
    if a.mode in ("n", "all"):
        for depth in a.depths.split(","):
            rows, path = [], os.path.join(a.out, f"bp_variance_vs_n_L{depth}{a.tag}.csv")
            for obs in obs_list:
                for model in ["qpa", "eqpa"]:
                    for n in range(a.nmin, a.nmax + 1):
                        L = 2 * n if depth == "2n" else int(depth)
                        run(rows, path, model, obs, n, L)
    if a.mode in ("L", "all"):
        rows, path = [], os.path.join(a.out, f"bp_variance_vs_L_n{a.nfix}{a.tag}.csv")
        for obs in obs_list:
            for model in ["qpa", "eqpa"]:
                for L in [int(x) for x in a.Ls.split(",")]:
                    run(rows, path, model, obs, a.nfix, L)

if __name__ == "__main__":
    main()
