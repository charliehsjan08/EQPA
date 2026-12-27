"""
hard_regime.py - the TFIM task in the regime where the theory says the HEA must fail:
    * more qubits (n = 12) and a deep circuit (L = n layers for BOTH models)
    * finite measurement shots (shot noise on gradients AND on predictions)
    * few training states (N_TRAIN = 4)

Shot-noise model: every expectation value  <O>  is reported as  <O> + N(0, 1/shots)
(the per-shot variance of O = (1/n) sum Z_i Z_{i+1} is <= 1). Each gradient component
from the parameter-shift rule is (C+ - C-)/2, so it gets noise of std  1/sqrt(2*shots).
We add that Gaussian noise to the exact adjoint gradient, which is statistically equivalent
for Gaussian shot noise and much faster than simulating every shot.

Run:  python hard_regime.py      (~10-15 min)
"""
import os, sys, time
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from circuits import eqnn_ansatz, hea_ansatz, zz_average
from tfim import make_dataset

N = int(os.environ.get("N", 12))
L = int(os.environ.get("L", N))
N_TRAIN = int(os.environ.get("N_TRAIN", 4))
SHOTS = int(os.environ.get("SHOTS", 1000))
STEPS = int(os.environ.get("STEPS", 100))
SEEDS = [0, 1, 2]

h_train = np.linspace(0.3, 1.7, N_TRAIN)
h_test = np.random.default_rng(99).uniform(0.1, 2.0, 40)
X_train, y_train = make_dataset(N, h_train)
X_test, y_test = make_dataset(N, h_test)
dev = qml.device("lightning.qubit", wires=N)
OBS = zz_average(N)


def make_circuit(kind):
    @qml.qnode(dev, diff_method="adjoint")
    def circ(params, state):
        qml.StatePrep(state, wires=range(N))
        (eqnn_ansatz if kind == "eqnn" else hea_ansatz)(params, N)
        return qml.expval(OBS)
    return circ


def run(kind, seed):
    rng = np.random.default_rng(seed)
    shp = (L, 2) if kind == "eqnn" else (L, N, 2)
    params = pnp.array(rng.uniform(0, 2 * np.pi, shp), requires_grad=True)
    w, b = 1.0, 0.0
    circ = make_circuit(kind)
    dcirc = qml.grad(circ, argnums=0)
    sig_e, sig_g = 1 / np.sqrt(SHOTS), 1 / np.sqrt(2 * SHOTS)
    # Adam state
    m = np.zeros(params.shape); v = np.zeros(params.shape); mw = vw = mb = vb = 0.0
    lr, b1, b2, eps = 0.05, 0.9, 0.999, 1e-8
    hist, gnorm = [], []
    for t in range(1, STEPS + 1):
        gp = np.zeros(params.shape); gw = gb = 0.0; loss = 0.0
        for x, y in zip(X_train, y_train):
            e = float(circ(params, x)) + rng.normal(0, sig_e)          # noisy <O>
            ge = np.array(dcirc(params, x)) + rng.normal(0, sig_g, params.shape)  # noisy grad
            r = w * e + b - y
            loss += r ** 2 / len(y_train)
            gp += 2 * r * w * ge / len(y_train)
            gw += 2 * r * e / len(y_train); gb += 2 * r / len(y_train)
        hist.append(loss); gnorm.append(np.sqrt(np.mean(gp ** 2)))
        m = b1 * m + (1 - b1) * gp; v = b2 * v + (1 - b2) * gp ** 2
        params = pnp.array(params - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps),
                           requires_grad=True)
        mw = b1 * mw + (1 - b1) * gw; vw = b2 * vw + (1 - b2) * gw ** 2
        mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb ** 2
        w -= lr * (mw / (1 - b1 ** t)) / (np.sqrt(vw / (1 - b2 ** t)) + eps)
        b -= lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
    pred = lambda X: np.sign([w * (float(circ(params, x)) + rng.normal(0, sig_e)) + b for x in X])
    acc_tr = float(np.mean(pred(X_train) == y_train))
    acc_te = float(np.mean(pred(X_test) == y_test))
    # signal range: how much does the noiseless <O> actually vary across test states?
    outs = [float(circ(params, x)) for x in X_test]
    return hist, acc_tr, acc_te, float(np.ptp(outs)), gnorm


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs("results", exist_ok=True)
    tag = f"n{N}_L{L}_N{N_TRAIN}_shots{SHOTS}"
    lines = [f"setting: n={N}, L={L}, N_train={N_TRAIN}, shots={SHOTS}, steps={STEPS}"]
    print(lines[0], flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for kind, c in [("eqnn", "C1"), ("hea", "C0")]:
        for s in SEEDS:
            t0 = time.time()
            hist, tr, te, rng_out, gn = run(kind, s)
            msg = (f"{kind:>5} seed={s} final loss={hist[-1]:.3f} train acc={tr:.2f} "
                   f"test acc={te:.2f} output spread over test set={rng_out:.4f} "
                   f"rms grad(start)={gn[0]:.2e} ({time.time()-t0:.0f}s)")
            print(msg, flush=True); lines.append(msg)
            ax[0].plot(hist, color=c, alpha=.7, label=kind.upper() if s == 0 else None)
            ax[1].semilogy(gn, color=c, alpha=.7, label=kind.upper() if s == 0 else None)
    ax[0].set(xlabel="Adam step", ylabel="training MSE (noisy)", title=f"Training, {tag}")
    ax[1].axhline(1 / np.sqrt(2 * SHOTS), color="k", ls="--", lw=1, label="shot-noise level")
    ax[1].set(xlabel="Adam step", ylabel="rms gradient (noisy)", title="Gradient size vs shot noise")
    for a in ax: a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"results/hard_regime_{tag}.png", dpi=160)
    open(f"results/hard_regime_{tag}.txt", "w").write("\n".join(lines) + "\n")
