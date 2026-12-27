"""
grad_variance.py - empirical barren-plateau test.

For each n, sample random parameters theta ~ Uniform[0, 2pi) and compute
    dC/dtheta_k ,   C(theta) = <+|^n U(theta)^dag  Z_0 Z_1  U(theta) |+>^n
for one parameter k in the middle of the circuit. Report Var_theta[dC/dtheta_k].

Expected (see notes/part1 and notes/part2):
  HEA            : Var ~ 2^{-n}   (DLA = su(2^n), deep circuit ~ approximate 2-design)
  EQNN (shared)  : Var ~ 1/poly(n)  (DLA dim 3n-1)
  Z2 unshared    : Var ~ 1/poly(n)  (DLA = so(2n) + so(2n), dim 2n(2n-1))

Run:  python grad_variance.py      (~5-10 min on a laptop; lower N_SAMPLES to go faster)
"""
import csv, os, time
import numpy as np
import pennylane as qml
from pennylane import numpy as pnp
from circuits import eqnn_ansatz, eqnn_unshared_ansatz, hea_ansatz, local_zz

N_SAMPLES = 200
NS = list(range(2, 11))
DEPTH = lambda n: 2 * n          # deep enough to (approximately) saturate the DLA
rng = np.random.default_rng(1234)


def make_cost(model, n):
    dev = qml.device("lightning.qubit", wires=n)

    @qml.qnode(dev, diff_method="adjoint")
    def cost(params):
        for i in range(n):
            qml.Hadamard(wires=i)                    # input state |+>^n  (P|+>^n = |+>^n)
        if model == "hea":
            hea_ansatz(params, n)
        elif model == "eqnn":
            eqnn_ansatz(params, n)
        else:
            eqnn_unshared_ansatz(params, n)
        return qml.expval(local_zz())
    return cost


def shape(model, n, L):
    return {"hea": (L, n, 2), "eqnn": (L, 2), "eqnn_unshared": (L, 2, n)}[model]


def middle_index(model, n, L):
    l = L // 2
    return {"hea": (l, 0, 0), "eqnn": (l, 0), "eqnn_unshared": (l, 0, 0)}[model]


def run():
    rows = []
    for model in ["hea", "eqnn", "eqnn_unshared"]:
        for n in NS:
            L = DEPTH(n)
            cost = make_cost(model, n)
            grad_fn = qml.grad(cost)
            k = middle_index(model, n, L)
            t0 = time.time()
            g = []
            for _ in range(N_SAMPLES):
                p = pnp.array(rng.uniform(0, 2 * np.pi, shape(model, n, L)), requires_grad=True)
                g.append(grad_fn(p)[k])
            var = float(np.var(g))
            rows.append(dict(model=model, n=n, layers=L, var_grad=var))
            print(f"{model:>14} n={n:2d} L={L:2d}  Var[dC/dtheta] = {var:.3e}   "
                  f"({time.time()-t0:.1f}s)", flush=True)
    os.makedirs("results", exist_ok=True)
    with open("results/grad_variance.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    plot(rows)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"hea": "HEA (no symmetry)", "eqnn": "EQNN, shared params (Z2 x transl.)",
              "eqnn_unshared": "Z2-only, unshared params"}
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for m, mk in zip(labels, ["o", "s", "^"]):
        r = [x for x in rows if x["model"] == m]
        ax.semilogy([x["n"] for x in r], [x["var_grad"] for x in r], marker=mk, label=labels[m])
    ns = np.array(NS)
    ax.semilogy(ns, 1.0 / (2 ** (ns + 1)), "k--", lw=1, label=r"Haar 2-design: $\approx 2^{-(n+1)}$")
    ax.set_xlabel("number of qubits n")
    ax.set_ylabel(r"Var$_\theta[\partial_k C]$")
    ax.set_title("Gradient variance, depth L = 2n, O = Z0 Z1")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("results/grad_variance.png", dpi=160)
    print("saved results/grad_variance.png")


if __name__ == "__main__":
    run()
