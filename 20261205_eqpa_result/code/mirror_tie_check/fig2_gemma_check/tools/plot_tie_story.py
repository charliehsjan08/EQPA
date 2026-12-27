#!/usr/bin/env python3
"""Report Fig. 8 (2026-12-04): the mirror-tie story in four panels, minimal text.
(a) |+>^n makes mirrored chunks a mirror pair (same LoRA rows, same delta-logit).
(b) Pairs alone do not explain it: gemma-2b blows up at n = 5, 4, gemma-2-2b (same pairing) does not.
(c) Base-model logit gap g decides: loss floor softplus(-g). Small gap -> pair becomes a mirror tie.
(d) Predicted floor penalty vs measured EQPA v1 - QPA (8 configs).
Numbers: notes/writeup/result.md sec 7.2 and Table gemma2b of the report (logit_gap.py output).
Writes figures/mirror_tie/eqpa_tie_story.pdf/.png (does not overwrite eqpa_tie_explained.png).

    python experiment/mirror_tie_check/fig2_gemma_check/tools/plot_tie_story.py
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[4] / 'figures' / 'mirror_tie'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 9.5, 'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})
C2B, C22B, CZ = '#d1495b', '#2a9d8f', '#6c757d'

NM = [8192, 16258, 32768, 65536]; NQ = [7, 6, 5, 4]
d2b = [1.4302 - 1.4332, 1.4285 - 1.4292, 1.4475 - 1.4286, 1.4640 - 1.4287]      # gemma-2b  v1|+> - QPA
d22b = [-0.0005, -0.0009, +0.0005, +0.0004]                                    # gemma-2-2b
dz = [None, 1.4279 - 1.4292, 1.4286 - 1.4286, 1.4275 - 1.4287]                 # gemma-2b  v1|0> - QPA
pred2b = [0.0008, 0.0007, 0.0236, 0.0428]; pred22b = [0.0013, 0.0014, 0.0014, 0.0014]

fig, axs = plt.subplots(1, 4, figsize=(13.5, 3.5), gridspec_kw=dict(width_ratios=[1.25, 1, 1, 1], wspace=0.38))

# (a) mirror pair
ax = axs[0]; ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
ax.set_title('(a) $|+\\rangle^{\\otimes n}$ creates mirror pairs')
K = 8; w = 1.1
for i in range(K):
    col = ['#264653', '#2a9d8f', '#e9c46a', '#f4a261'][min(i, K - 1 - i)]
    ax.add_patch(FancyBboxPatch((0.4 + i * w, 6.2), w - 0.15, 1.0, boxstyle='round,pad=0.02', fc=col, ec='none', alpha=0.85))
    ax.text(0.4 + i * w + (w - 0.15) / 2, 6.7, str(i), ha='center', va='center', color='white', fontsize=8, fontweight='bold')
for i in range(K // 2):
    x1 = 0.4 + i * w + (w - 0.15) / 2; x2 = 0.4 + (K - 1 - i) * w + (w - 0.15) / 2
    ax.add_patch(FancyArrowPatch((x1, 7.3), (x2, 7.3), connectionstyle='arc3,rad=-0.35', arrowstyle='<->',
                                 mutation_scale=8, lw=0.9, color='#555'))
ax.text(5.0, 9.6, '$p_i = p_{\\bar i}$,  $\\bar i = 2^n-1-i$', ha='center', fontsize=10)
ax.text(0.4, 5.6, 'chunk index $i$ (blocks of token ids)', fontsize=8, color='#555')
ax.text(5.0, 3.6, 'affine map $\\Rightarrow$ same LoRA rows', ha='center', fontsize=9.5)
ax.text(5.0, 2.2, '$t$ and partner $t\'$: same $\\Delta\\ell$', ha='center', fontsize=9.5)
ax.annotate('', (5.0, 4.4), (5.0, 5.4), arrowprops=dict(arrowstyle='->', lw=1.2, color='#333'))
ax.text(5.0, 0.6, 'harmful?', ha='center', fontsize=10, fontweight='bold', color=C2B)

# (b) blow-up only on gemma-2b
ax = axs[1]; ax.set_title('(b) Same pairs, different outcome')
ax.axhline(0, color='#999', lw=0.8)
ax.plot(NQ, d2b, 'o-', color=C2B, label='gemma-2b, $|+\\rangle$')
ax.plot(NQ, d22b, 's-', color=C22B, label='gemma-2-2b, $|+\\rangle$')
ax.plot(NQ[1:], dz[1:], 'D--', color=CZ, ms=5, label='gemma-2b, $|0\\rangle$')
ax.text(4.6, 0.020, 'blow-up', ha='left', va='center', fontsize=9, color=C2B)
ax.set_xticks(NQ); ax.invert_xaxis(); ax.set_xlabel('qubits $n$  (larger $n_{\\mathrm{mlp}}$ $\\rightarrow$)')
ax.set_ylabel('EQPA v1 $-$ QPA  (test PPL)'); ax.legend(fontsize=7.5, loc='upper left'); ax.grid(alpha=0.25)

# (c) logit gap decides
ax = axs[2]; ax.set_title('(c) Base-model logit gap decides')
g = np.linspace(-2, 12, 300); f = np.log1p(np.exp(-g))
ax.plot(g, f, color='k', lw=1.4)
ax.axvspan(-2, 5, color=C2B, alpha=0.12); ax.axvspan(5, 12, color=C22B, alpha=0.10)
ax.text(1.5, 1.45, 'small gap\n$\\Rightarrow$ mirror tie\n(loss floor)', ha='center', fontsize=8.5, color=C2B)
ax.text(8.5, 1.45, 'large gap\n$\\Rightarrow$ harmless\nmirror pair', ha='center', fontsize=8.5, color='#1d6f65')
ax.set_xlim(-2, 12); ax.set_ylim(0, 2.3)
ax.set_xlabel('gap $g=\\ell_t-\\ell_{t\'}$ (nats)'); ax.set_ylabel('floor $=\\log(1+e^{-g})$  (nats)')

# (d) prediction vs measurement
ax = axs[3]; ax.set_title('(d) Loss floor predicts the blow-up')
lim = [-0.006, 0.047]; ax.plot(lim, lim, color='#999', lw=0.8, ls='--')
ax.scatter(pred2b, d2b, s=45, color=C2B, edgecolor='k', lw=0.5, label='gemma-2b', zorder=3)
ax.scatter(pred22b, d22b, s=45, marker='s', color=C22B, edgecolor='k', lw=0.5, label='gemma-2-2b', zorder=3)
for q, x, y in zip(NQ[2:], pred2b[2:], d2b[2:]):
    ax.annotate('$n={}$'.format(q), (x, y), xytext=(-30, 4), textcoords='offset points', fontsize=8)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('predicted PPL penalty (base model only)'); ax.set_ylabel('measured EQPA v1 $-$ QPA')
ax.legend(fontsize=7.5, loc='upper left'); ax.grid(alpha=0.25)

for ext in ('pdf', 'png'):
    fig.savefig(OUT / 'eqpa_tie_story.{}'.format(ext), dpi=200, bbox_inches='tight')
print('wrote', OUT / 'eqpa_tie_story.pdf')
