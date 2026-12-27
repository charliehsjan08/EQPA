"""Draw the QPA and EQPA quantum ansatz circuits as two separate figures.

QPA  (authors' QLayer, qpa_lora.py):  |0>^7, 8 x [RY on every qubit -> CNOT ladder (0,1)...(5,6)]
EQPA (our QLayer, eqpa_lora.py):      |0>^7 -> H^7 (|+>^7), 8 x [RZZ on bonds (0,1)...(5,6) -> RX on every qubit]
The RZZ gates commute, so they are drawn in two brick columns (even bonds, odd bonds).

Usage:  python draw_ansatz_circuits.py            (writes to ../../figures/circuits/)
        python draw_ansatz_circuits.py --out DIR
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle

N = 7          # qubits
DEPTH = 8      # repeated blocks
DY = 1.0       # wire spacing

C_RY = ("#dbe8f6", "#2c4a6e")    # (face, edge)
C_RX = ("#dbe8f6", "#2c4a6e")
C_RZZ = ("#fde2c4", "#8a4b0f")
C_H = ("#eeeeee", "#444444")
C_BLOCK = "#555555"

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "cm"})


def y(q):
    return -q * DY


def box(ax, xc, yc, w, h, text, colors, fs=11):
    face, edge = colors
    ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h,
                                boxstyle="round,pad=0,rounding_size=0.06",
                                fc=face, ec=edge, lw=1.3, zorder=3))
    ax.text(xc, yc, text, ha="center", va="center", fontsize=fs, zorder=4)


def wires(ax, x0, x1):
    for q in range(N):
        ax.plot([x0, x1], [y(q), y(q)], color="black", lw=1.0, zorder=1)
        ax.text(x0 - 0.15, y(q), rf"$q_{q}\;\;|0\rangle$", ha="right", va="center", fontsize=13)


def repeat_box(ax, x0, x1, label_x):
    pad = 0.5
    ax.add_patch(Rectangle((x0, y(N - 1) - pad), x1 - x0, (N - 1) * DY + 2 * pad,
                           fill=False, ls=(0, (5, 3)), lw=1.3, ec=C_BLOCK, zorder=2))
    ax.text(x1 - 0.08, y(N - 1) - pad - 0.08, r"$\times\,L$", ha="right", va="top",
            fontsize=18)


def cnot(ax, x, c, t):
    ax.plot([x, x], [y(c), y(t) - 0.22 * (1 if t > c else -1)], color="black", lw=1.3, zorder=3)
    ax.add_patch(Circle((x, y(c)), 0.08, color="black", zorder=4))
    ax.add_patch(Circle((x, y(t)), 0.22, fc="white", ec="black", lw=1.3, zorder=4))
    ax.plot([x - 0.22, x + 0.22], [y(t), y(t)], color="black", lw=1.3, zorder=5)
    ax.plot([x, x], [y(t) - 0.22, y(t) + 0.22], color="black", lw=1.3, zorder=5)


def rzz(ax, xc, q):
    face, edge = C_RZZ
    w, h = 1.45, DY + 0.55
    ax.add_patch(FancyBboxPatch((xc - w / 2, y(q + 1) - 0.275), w, h,
                                boxstyle="round,pad=0,rounding_size=0.06",
                                fc=face, ec=edge, lw=1.3, zorder=3))
    ax.text(xc, (y(q) + y(q + 1)) / 2, rf"$R_{{ZZ}}(\phi_{{k,{q}}})$",
            ha="center", va="center", fontsize=12, zorder=4)


def finish(fig, ax, xmax, title, out, name):
    ax.set_xlim(-1.6, xmax)
    ax.set_ylim(y(N - 1) - 1.2, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=15, loc="left", pad=4)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=300 if ext == "png" else None,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out / f"{name}.png/.pdf")


def draw_qpa(out):
    fig, ax = plt.subplots(figsize=(10, 6.2))
    x_ry = 0.9
    x_c0, dx_c = 2.1, 0.65
    x_end = x_c0 + dx_c * (N - 2) + 0.6
    wires(ax, -0.3, x_end + 0.5)
    for q in range(N):
        box(ax, x_ry, y(q), 1.3, 0.6, rf"$R_Y(\theta_{{k,{q}}})$", C_RY, fs=12)
    for i in range(N - 1):
        cnot(ax, x_c0 + i * dx_c, i, i + 1)
    repeat_box(ax, 0.05, x_end, x_end + 0.25)
    finish(fig, ax, x_end + 0.6,
           r"QPA ansatz (original paper): 7 qubits, depth $L$", out, "qpa_ansatz_circuit")


def draw_eqpa(out):
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    x_h = 0.45
    x_rzz_a, x_rzz_b = 1.95, 3.55
    x_rx = 5.15
    x_end = x_rx + 0.85
    wires(ax, -0.3, x_end + 0.5)
    for q in range(N):
        box(ax, x_h, y(q), 0.55, 0.6, r"$H$", C_H, fs=13)
    for q in range(0, N - 1, 2):
        rzz(ax, x_rzz_a, q)
    for q in range(1, N - 1, 2):
        rzz(ax, x_rzz_b, q)
    for q in range(N):
        box(ax, x_rx, y(q), 1.3, 0.6, rf"$R_X(\theta_{{k,{q}}})$", C_RX, fs=12)
    repeat_box(ax, 1.05, x_end, x_end + 0.25)
    finish(fig, ax, x_end + 0.6,
           r"EQPA ansatz (ours): $|+\rangle^{\otimes 7}$ input, 7 qubits, depth $L$", out, "eqpa_ansatz_circuit")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=here.parent.parent / "figures" / "circuits")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    draw_qpa(args.out)
    draw_eqpa(args.out)
