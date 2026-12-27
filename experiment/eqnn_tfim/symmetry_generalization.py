"""
symmetry_generalization.py - the HARD task: generalising across a broken symmetry.

Physics: a real ferromagnet spontaneously picks a direction. We model this with a tiny
longitudinal field eps that breaks the Z2 symmetry:
        H(h, eps) = - sum Z_i Z_{i+1} - h sum X_i - eps sum Z_i ,    eps = +-0.01
For h < 1 the ground state is magnetised UP (eps > 0) or DOWN (eps < 0). Since
P H(h, eps) P = H(h, -eps), the two are exact images of each other: |psi_down> = P|psi_up>.
The label is the PHASE (ordered +1 / disordered -1), which does not care about the direction.

Protocol (out-of-distribution generalisation):
    train : 8 states, h in [0.2, 1.8], ALL magnetised UP (same stray field)
    test A: 60 new states, magnetised UP          (in-distribution)
    test B: the same 60 states, magnetised DOWN    (symmetry-transformed)

Prediction from theory: the EQNN satisfies f(P rho P) = f(rho) EXACTLY, so its accuracy on
test B equals test A. The HEA can learn the shortcut "magnetisation up => ordered", which
fails on test B.

Run:  python symmetry_generalization.py     (~3-5 min)
"""
import os, time
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from circuits import eqnn_ansatz, hea_ansatz, zz_average
from tfim import broken_ground_state

N = int(os.environ.get("N", 8))
L = int(os.environ.get("L", 3))
EPS = 0.01
STEPS = 150
SEEDS = [0, 1, 2]

h_train = np.linspace(0.2, 1.8, 8)
h_test = np.random.default_rng(99).uniform(0.1, 2.0, 60)
lab = lambda hs: np.where(hs < 1.0, 1.0, -1.0)
X_train = [broken_ground_state(N, h, +EPS) for h in h_train]; y_train = lab(h_train)
X_up = [broken_ground_state(N, h, +EPS) for h in h_test]
X_down = [broken_ground_state(N, h, -EPS) for h in h_test]; y_test = lab(h_test)
dev = qml.device("lightning.qubit", wires=N)

MODELS = {
    "EQNN  (readout avg ZZ)": ("eqnn", zz_average(N)),
    "HEA   (readout Z_0)":    ("hea", qml.Z(0)),
    "HEA   (readout avg ZZ)": ("hea", zz_average(N)),
}


def train(kind, obs, seed):
    rng = np.random.default_rng(seed)
    shp = (L, 2) if kind == "eqnn" else (L, N, 2)

    @qml.qnode(dev, diff_method="adjoint")
    def circ(params, state):
        qml.StatePrep(state, wires=range(N))
        (eqnn_ansatz if kind == "eqnn" else hea_ansatz)(params, N)
        return qml.expval(obs)

    params = pnp.array(rng.uniform(0, 2 * np.pi, shp), requires_grad=True)
    wb = pnp.array([1.0, 0.0], requires_grad=True)
    f = lambda p, wb, X: pnp.stack([wb[0] * circ(p, x) + wb[1] for x in X])
    loss = lambda p, wb: pnp.mean((f(p, wb, X_train) - y_train) ** 2)
    opt = qml.AdamOptimizer(0.05)
    for _ in range(STEPS):
        (params, wb), _l = opt.step_and_cost(loss, params, wb)
    acc = lambda X, y: float(np.mean(np.sign(f(params, wb, X)) == y))
    return acc(X_train, y_train), acc(X_up, y_test), acc(X_down, y_test), \
        np.array(f(params, wb, X_up)), np.array(f(params, wb, X_down))


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs("results", exist_ok=True)
    lines = [f"n={N}, L={L}, eps={EPS}, steps={STEPS}; train on 8 UP states; test 60 UP and 60 DOWN"]
    print(lines[0], flush=True)
    summary = {}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    order = np.argsort(h_test)
    for ax, (name, (kind, obs)) in zip(axes, MODELS.items()):
        res = []
        for s in SEEDS:
            t0 = time.time()
            tr, up, down, fu, fd = train(kind, obs, s)
            res.append((tr, up, down))
            msg = f"{name} seed={s}: train={tr:.2f}  test UP={up:.2f}  test DOWN={down:.2f} ({time.time()-t0:.0f}s)"
            print(msg, flush=True); lines.append(msg)
            if s == 0:
                ax.plot(h_test[order], fu[order], "o-", ms=3, label="test, magnetised UP")
                ax.plot(h_test[order], fd[order], "s--", ms=3, label="test, magnetised DOWN")
        r = np.array(res); summary[name] = r
        lines.append(f"{name} MEAN: test UP={r[:,1].mean():.2f}+-{r[:,1].std():.2f}  "
                     f"test DOWN={r[:,2].mean():.2f}+-{r[:,2].std():.2f}")
        print(lines[-1], flush=True)
        ax.axvline(1, color="k", ls=":", lw=1); ax.axhline(0, color="gray", lw=.5)
        ax.set_title(f"{name.strip()}\nUP acc {r[:,1].mean():.2f}, DOWN acc {r[:,2].mean():.2f}", fontsize=10)
        ax.set_xlabel("transverse field h"); ax.grid(alpha=.3)
    axes[0].set_ylabel("model output f (sign = predicted phase)"); axes[0].legend(fontsize=8)
    fig.suptitle("Train on up-magnetised states only; test on up AND down (spin-flipped) states")
    fig.tight_layout(); fig.savefig("results/symmetry_generalization.png", dpi=160)
    open("results/symmetry_generalization.txt", "w").write("\n".join(lines) + "\n")
