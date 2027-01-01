"""plot_bp_loss.py - figure + table for bp_loss.py.

  python tools/plot_bp_loss.py --out outputs [--fig-dir outputs/figures]
Reads  outputs/{qpa,eqpa}_{all,theta}/summary.json (whatever exists)
Writes <fig-dir>/bp_loss_vs_qubits.pdf/.png, <fig-dir>/bp_loss_results.csv, <fig-dir>/bp_loss_slopes.txt
Panels: (a) Var_theta[dL/dtheta_j] averaged over j; (b) size of the classical gradient that reaches the circuit,
E||dL/dp||^2 and E||dL/dx||^2 (x = readout feature); (c) (a) divided by E||dL/dx||^2.
Slopes are least-squares fits of log2(y) vs n (y ~ 2^(slope n)).
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"qpa": "#d1495b", "eqpa": "#2e86ab"}          # same colours as bp_variance/plot_bp.py
NAME = {"qpa": r"QPA ($R_Y$+CNOT)", "eqpa": r"EQPA ($R_{ZZ}$+$R_X$, $s=0.5$)"}
STYLE = {"all": dict(ls="-", marker="o"), "theta": dict(ls="--", marker="s", mfc="white")}
REDRAW = {"all": r"$\theta$ + MLP redrawn", "theta": r"only $\theta$ redrawn"}


def slope(n, y):
    n, y = np.asarray(n, float), np.asarray(y, float)
    ok = y > 0
    return np.polyfit(n[ok], np.log2(y[ok]), 1)[0] if ok.sum() >= 2 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument("--fig-dir", type=Path)
    a = ap.parse_args()
    fig_dir = a.fig_dir or a.out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    runs = {}
    for m in ("qpa", "eqpa"):
        for r in ("all", "theta"):
            f = a.out / f"{m}_{r}" / "summary.json"
            if f.exists():
                runs[m, r] = sorted(json.loads(f.read_text())["results"], key=lambda x: x["n_qubit"])
    if not runs:
        raise SystemExit("no summary.json under " + str(a.out))

    rows = [x for v in runs.values() for x in v]
    keys = list(rows[0].keys())
    with open(fig_dir / "bp_loss_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))
    lines = []
    for (m, r), res in runs.items():
        n = [x["n_qubit"] for x in res]
        v = np.array([x["var_mean"] for x in res])
        lo = np.array([x["var_mean_lo"] for x in res]); hi = np.array([x["var_mean_hi"] for x in res])
        d2 = [x["mean_d_sq"] for x in res]; e2 = [x["mean_e_sq"] for x in res]
        norm = v / np.array(e2)
        lab = f"{NAME[m]}, {REDRAW[r]}"
        ax[0].errorbar(n, v, yerr=[np.clip(v - lo, 0, None), np.clip(hi - v, 0, None)], color=COL[m], capsize=2, label=lab, **STYLE[r])
        if r == "all":
            ax[1].plot(n, d2, color=COL[m], ls="-", marker="o", label=rf"{NAME[m]}: $E\|\partial L/\partial p\|^2$")
            ax[1].plot(n, e2, color=COL[m], ls=":", marker="^", label=rf"{NAME[m]}: $E\|\partial L/\partial x\|^2$")
        ax[2].plot(n, norm, color=COL[m], label=lab, **STYLE[r])
        lines.append(f"{m:4s} {r:5s}  Var(dL/dtheta) ~ 2^({slope(n, v):+.2f} n)   "
                     f"E|dL/dp|^2 ~ 2^({slope(n, d2):+.2f} n)   E|dL/dx|^2 ~ 2^({slope(n, e2):+.2f} n)   "
                     f"Var/E|dL/dx|^2 ~ 2^({slope(n, norm):+.2f} n)   "
                     f"Var at n={n[0]}: {v[0]:.3e}, n={n[-1]}: {v[-1]:.3e}")
    nn = np.arange(4, 15)
    for i, t in enumerate([r"Var$_\theta[\partial\mathcal{L}/\partial\theta_j]$ (mean over $j$)",
                           "classical gradient reaching the circuit",
                           r"Var$[\partial\mathcal{L}/\partial\theta_j]\,/\,E\|\partial\mathcal{L}/\partial x\|^2$"]):
        ax[i].set_yscale("log", base=10)
        ax[i].set_xlabel("qubits $n$  (GPT-2, $r=4$, $n_{\\rm mlp}=2^{18-n}$ approx.)" if i == 0 else "qubits $n$")
        ax[i].set_title(t, fontsize=10)
        ax[i].grid(alpha=0.3, which="both")
        ax[i].set_xticks(range(5, 15))
    ref = runs.get(("qpa", "all")) or next(iter(runs.values()))
    y0 = ref[0]["var_mean"] * 2 ** ref[0]["n_qubit"]
    ax[0].plot(nn, y0 * 2.0 ** -nn, color="0.6", lw=1, ls=":", label=r"$\propto 2^{-n}$")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    ax[2].legend(fontsize=7)
    fig.suptitle("Barren-plateau test on the real GPT-2 training loss at random initialisation "
                 "(L = 8, 500 draws per point, one fixed WikiText-2 batch)", fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"bp_loss_vs_qubits.{ext}", dpi=200)
    txt = "\n".join(lines)
    (fig_dir / "bp_loss_slopes.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
