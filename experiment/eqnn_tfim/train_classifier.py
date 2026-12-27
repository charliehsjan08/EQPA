"""
train_classifier.py - the Week-4 demo: classify TFIM ground states as
ordered (h < 1, label +1) vs disordered (h > 1, label -1).

Model:   f_theta(rho) = w * Tr[ U(theta) rho U(theta)^dag O ] + b,   O = (1/n) sum_i Z_i Z_{i+1}
Loss :   mean squared error  (1/M) sum_m (f(rho_m) - y_m)^2
Predict: sign(f)

We train EQNN (shared, 2L angles) and HEA (2nL angles) on the SAME small training set and
compare test accuracy. Ground states enter via amplitude state preparation (qml.StatePrep),
which is fine for a simulation study (see roadmap Sec. 3.5 for a hardware-friendly option).

Run:  python train_classifier.py
"""
import os
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from circuits import eqnn_ansatz, hea_ansatz, zz_average
from tfim import make_dataset

N = 8
L = 3
N_TRAIN = 8
STEPS = 120
SEEDS = [0, 1, 2]

h_train = np.linspace(0.2, 1.8, N_TRAIN)
h_test = np.random.default_rng(99).uniform(0.1, 2.0, 60)
X_train, y_train = make_dataset(N, h_train)
X_test, y_test = make_dataset(N, h_test)

dev = qml.device("default.qubit", wires=N)


def make_model(kind):
    @qml.qnode(dev, diff_method="backprop")
    def circuit(params, state):
        qml.StatePrep(state, wires=range(N))
        if kind == "eqnn":
            eqnn_ansatz(params, N)
        else:
            hea_ansatz(params, N)
        return qml.expval(zz_average(N))
    return circuit


def train(kind, seed):
    rng = np.random.default_rng(seed)
    shp = (L, 2) if kind == "eqnn" else (L, N, 2)
    params = pnp.array(rng.uniform(0, 2 * np.pi, shp), requires_grad=True)
    wb = pnp.array([1.0, 0.0], requires_grad=True)
    circ = make_model(kind)

    def predict(params, wb, X):
        return pnp.stack([wb[0] * circ(params, x) + wb[1] for x in X])

    def loss(params, wb):
        return pnp.mean((predict(params, wb, X_train) - y_train) ** 2)

    opt = qml.AdamOptimizer(0.05)
    hist = []
    for step in range(STEPS):
        (params, wb), l = opt.step_and_cost(loss, params, wb)
        hist.append(float(l))
    acc = lambda X, y: float(np.mean(np.sign(predict(params, wb, X)) == y))
    return hist, acc(X_train, y_train), acc(X_test, y_test), params, wb, circ


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs("results", exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    lines = []
    for kind, color in [("eqnn", "C1"), ("hea", "C0")]:
        for seed in SEEDS:
            hist, tr, te, params, wb, circ = train(kind, seed)
            msg = f"{kind:>5} seed={seed}  final loss={hist[-1]:.3f}  train acc={tr:.2f}  test acc={te:.2f}"
            print(msg, flush=True); lines.append(msg)
            ax[0].plot(hist, color=color, alpha=0.7, label=kind.upper() if seed == 0 else None)
            if seed == 0:
                hs = np.linspace(0.1, 2.0, 40)
                Xs, _ = make_dataset(N, hs)
                ax[1].plot(hs, [float(wb[0] * circ(params, x) + wb[1]) for x in Xs],
                           color=color, label=f"{kind.upper()} output")
    ax[0].set_xlabel("Adam step"); ax[0].set_ylabel("training MSE"); ax[0].set_yscale("log")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title(f"Training, n={N}, L={L}, {N_TRAIN} training states")
    ax[1].axvline(1.0, color="k", ls="--", lw=1); ax[1].axhline(0, color="gray", lw=0.5)
    ax[1].scatter(h_train, y_train, color="k", zorder=5, label="training labels")
    ax[1].set_xlabel("transverse field h"); ax[1].set_ylabel("model output f(h)")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3); ax[1].set_title("Learned decision function (seed 0)")
    fig.tight_layout(); fig.savefig("results/classifier.png", dpi=160)
    with open("results/classifier_log.txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("saved results/classifier.png")
