"""
plot_bp.py - figures for bp_variance.py.

  python plot_bp.py --csv-dir results --fig-dir figures [--tag ""]
Reads  bp_variance_vs_n_L8<tag>.csv, bp_variance_vs_n_L2n<tag>.csv, bp_variance_vs_L_n<nfix><tag>.csv
Writes bp_variance_vs_qubits<tag>.pdf/.png, bp_variance_vs_L<tag>.pdf/.png, bp_slopes<tag>.txt
"""
import argparse, csv, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = {"qpa": "#7b8fc7", "eqpa": "#2a9d8f"}  # 2026-12-16: same colours as Fig. 2
NAME = {"qpa": r"QPA ($R_Y$+CNOT)", "eqpa": r"EQPA ($R_{ZZ}$+$R_X$)"}
OBS = {"zz": r"$O=Z_0Z_1$ (local)", "rand": r"random diagonal $D$",
       "readout": "QPA readout, random $r_i$"}


def obs_present(rows_list):
    have = {r["obs"] for rows in rows_list for r in rows}
    return [o for o in ("zz", "rand", "readout") if o in have and o in OBSSEL]


OBSSEL = ("zz", "rand", "readout")


def load(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("n", "L", "n_params", "samples"):
            r[k] = int(r[k])
        for k in ("var_mean", "var_mid", "var_min", "var_max", "mean_abs_grad", "median_abs_grad"):
            if k in r:
                r[k] = float(r[k])
    return rows


def sel(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def slope(ns, vs, nmin=6):
    m = np.array(ns) >= nmin
    if m.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.array(ns)[m], np.log2(np.array(vs)[m]), 1)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", default="results")
    ap.add_argument("--fig-dir", default="figures")
    ap.add_argument("--tag", default="")
    ap.add_argument("--obs", default="zz,rand,readout", help="panels to draw")
    ap.add_argument("--real-loss", default="", help="2026-12-27: bp_loss_results.csv from real_loss/; adds panel (d)")
    a = ap.parse_args()
    global OBSSEL
    OBSSEL = tuple(a.obs.split(","))
    os.makedirs(a.fig_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 7.5})
    lines = []

    # ---------------- Var vs n: one panel per observable, L=2n solid, L=8 dashed
    dfiles = {d: os.path.join(a.csv_dir, f"bp_variance_vs_n_L{d}{a.tag}.csv") for d in ("2n", "8")}
    data = {d: load(p) for d, p in dfiles.items() if os.path.exists(p)}
    if data:
        obsl = obs_present(list(data.values()))
        npan = len(obsl) + (1 if a.real_loss else 0)
        if a.real_loss:   # 4 panels across the page: larger fonts so they stay readable
            plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "legend.fontsize": 8.5})
        fig, axs = plt.subplots(1, npan, figsize=(3.5 * npan, 2.9), squeeze=False)
        axs = axs[0]
        if a.real_loss:   # panel (d): Var of dL/dtheta of the real GPT-2 loss (theta + MLP redrawn), L = 8
            with open(a.real_loss) as fh:
                rl = [r for r in csv.DictReader(fh) if r["redraw"] == "all"]
            ax = axs[-1]
            for m in ("qpa", "eqpa"):
                r = sorted([x for x in rl if x["method"] == m], key=lambda x: int(x["n_qubit"]))
                ns = [int(x["n_qubit"]) for x in r]; vs = np.array([float(x["var_mean"]) for x in r])
                lo = np.array([float(x["var_mean_lo"]) for x in r]); hi = np.array([float(x["var_mean_hi"]) for x in r])
                ax.errorbar(ns, vs, yerr=[np.clip(vs - lo, 0, None), np.clip(hi - vs, 0, None)], color=COL[m],
                            ls="--", marker="s", mfc="none", ms=3.5, lw=1.2, capsize=1.5, label=f"{NAME[m]}, $L=8$")
                lines.append(f"real loss {m:4s}: log2 Var slope = {slope(ns, vs):+.3f}; Var(n={ns[0]}) = {vs[0]:.3e}, Var(n={ns[-1]}) = {vs[-1]:.3e}")
            ax.set_yscale("log")
            ax.set_xlabel("number of qubits $n$")
            ax.set_ylabel(r"$\overline{\mathrm{Var}}_{\theta,\mathrm{MLP}}[\partial_k \mathcal{L}]$")
            ax.set_title(r"real GPT-2 loss $\mathcal{L}$")
            ax.set_xlim(1.5, 14.5)
            ax.set_ylim(4e-3, 40)
            ax.grid(alpha=0.3, which="both", lw=0.4)
            ax.legend(loc="upper right", frameon=False)
        for ax, obs in zip(axs, obsl):
            nall = []
            for d, ls, mk, mfc in (("2n", "-", "o", None), ("8", "--", "s", "none")):
                if d not in data:
                    continue
                for m in ("qpa", "eqpa"):
                    r = sorted(sel(data[d], model=m, obs=obs), key=lambda x: x["n"])
                    if not r:
                        continue
                    ns = [x["n"] for x in r]; vs = [x["var_mean"] for x in r]; nall += ns
                    lab = f"{NAME[m]}, " + (r"$L=2n$" if d == "2n" else r"$L=8$")
                    kw = dict(color=COL[m], ls=ls, marker=mk, ms=3.5, lw=1.2, label=lab)
                    if mfc:
                        kw["mfc"] = mfc
                    ax.semilogy(ns, vs, **kw)
                    s = slope(ns, vs)
                    lines.append(f"vs n  obs={obs:4s} L={d:2s} {m:4s}: log2 Var slope (n>=6) = {s:+.3f}  "
                                 f"(Var x {2**s:.3f} per qubit); Var(n={ns[-1]}) = {vs[-1]:.3e}")
            if nall and obs != "readout":
                nn = np.arange(min(nall), max(nall) + 1)
                ref = 2.0 ** (-nn) * (1.0 if obs == "zz" else 0.5)
                ax.semilogy(nn, ref, color="0.55", lw=0.8, ls=":", label=r"$\propto 2^{-n}$")
            ax.set_xlabel("number of qubits $n$")
            ax.set_ylabel(r"$\overline{\mathrm{Var}}_{\theta}[\partial_k C]$")
            ax.set_title(OBS[obs])
            ax.grid(alpha=0.3, which="both", lw=0.4)
        axs[0].legend(loc="lower left", frameon=False)
        if a.real_loss:
            for ax in axs:
                ax.set_xticks([2, 6, 10, 14])
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(a.fig_dir, f"bp_variance_vs_qubits{a.tag}.{ext}"), dpi=200)
        plt.close(fig)

    # ---------------- Var vs L
    lf = sorted(glob.glob(os.path.join(a.csv_dir, f"bp_variance_vs_L_n*{a.tag}.csv")))
    lf = [p for p in lf if (a.tag or "_preview" not in p)
          and not p.endswith(("_zz.csv", "_rand.csv", "_readout.csv"))]
    if lf:
        rows = load(lf[0]); nfix = rows[0]["n"]
        obsl = obs_present([rows])
        fig, axs = plt.subplots(1, len(obsl), figsize=(3.5 * len(obsl), 2.9), squeeze=False)
        axs = axs[0]
        for ax, obs in zip(axs, obsl):
            for m in ("qpa", "eqpa"):
                r = sorted(sel(rows, model=m, obs=obs), key=lambda x: x["L"])
                if not r:
                    continue
                Ls = [x["L"] for x in r]; vs = [x["var_mean"] for x in r]
                ax.loglog(Ls, vs, color=COL[m], marker="o", ms=3.5, lw=1.2, label=NAME[m], base=2)
                lines.append(f"vs L  obs={obs:4s} n={nfix} {m:4s}: " +
                             ", ".join(f"L={L}:{v:.2e}" for L, v in zip(Ls, vs)))
            ax.axvline(2 * nfix, color="0.6", lw=0.7, ls=":")
            ax.set_xlabel(f"circuit depth $L$  ($n={nfix}$)")
            ax.set_ylabel(r"$\overline{\mathrm{Var}}_{\theta}[\partial_k C]$")
            ax.set_yscale("log")
            ax.set_title(OBS[obs])
            ax.grid(alpha=0.3, which="both", lw=0.4)
        axs[0].legend(loc="best", frameon=False)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(a.fig_dir, f"bp_variance_vs_L{a.tag}.{ext}"), dpi=200)
        plt.close(fig)

    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(a.csv_dir, f"bp_slopes{a.tag}.txt"), "w") as fh:
        fh.write(txt + "\n")


if __name__ == "__main__":
    main()
