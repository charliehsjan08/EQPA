"""One-page explanation of the EQPA |+>^n failure at 5 and 4 qubits (Gemma). Numbers from tools/tie_analysis.py
and the Fig. 2 / fig2_gemma_check runs. Writes figures/eqpa_tie_explained.png."""
import math, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Patch
plt.rcParams['font.family'] = ['DejaVu Sans', 'WenQuanYi Zen Hei']
R = 4
fig = plt.figure(figsize=(16, 11))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1.25, 1], hspace=0.32, wspace=0.32)

# (a) mechanism
ax = fig.add_subplot(gs[0, 0]); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 6)
ax.set_title('(a) Why mirrored chunks get the same LoRA weights', loc='left', fontsize=12, fontweight='bold')
boxes = [(0.1, 3.6, '|+⟩ⁿ input;\nall gates commute\nwith X⊗ⁿ'),
         (2.6, 3.6, 'p_i = p_{2ⁿ−1−i}\n⇒ x_i = x_{2ⁿ−1−i}'),
         (5.1, 3.6, 'chunk_i = u·x_i + v\n(MLP is affine;\n+ bit-label noise)'),
         (7.6, 3.6, 'chunk i and\nits mirror get\nthe SAME weights')]
for x, y, t in boxes:
    ax.add_patch(FancyBboxPatch((x, y), 2.2, 1.9, boxstyle='round,pad=0.08', fc='#eef3fb', ec='#3d5a80'))
    ax.text(x + 1.1, y + 0.95, t, ha='center', va='center', fontsize=10)
for x in (2.35, 4.85, 7.35):
    ax.annotate('', (x + 0.22, 4.55), (x - 0.05, 4.55), arrowprops=dict(arrowstyle='->', lw=1.6))
ax.text(0.1, 2.75, 'The flat weight vector is A (one row of r = 4 numbers per token id, ids in order), then B.',
        fontsize=10)
ax.text(0.1, 2.2, 'So a tie between chunk 0 and the last chunk makes the LOW ids (EOS, "the", ",", ".", "of"…)',
        fontsize=10)
ax.text(0.1, 1.65, 'share their LoRA rows with the HIGHEST ids (rare CJK / Korean / Lao characters).', fontsize=10)
ax.text(0.1, 0.9, 'Whether that happens depends only on c = ⌈m/n_mlp⌉ and n = ⌈log₂c⌉:', fontsize=10)
ax.text(0.1, -0.2, 'chunk 0 is tied iff 2ⁿ−1 < c, i.e. c = 2ⁿ: n_mlp 16258 (partner = B only),\n32768 and 65536 (partner = vocabulary tail ⇒ frequent words copied).',
        fontsize=10)

# (b) zoom strips
FREE, TOB, TOA = 0, 1, 2
COL = {FREE: '#4caf50', TOB: '#8bc3e6', TOA: '#e8590c'}
def status(V, H, nm, upto):
    A = V * R; m = A + R * H; c = math.ceil(m / nm); N = 2 ** math.ceil(math.log2(c))
    g = np.arange(upto * R); i, j = g // nm, g % nm; ip = N - 1 - i; gp = ip * nm + j
    s = np.full(len(g), FREE); tied = (ip < c) & (gp < m)
    s[tied & (gp >= A)] = TOB; s[tied & (gp < A)] = TOA
    return s[::R]
ax = fig.add_subplot(gs[0, 1])
ax.set_title('(b) Gemma, token ids 0–12,000: who keeps its own row?', loc='left', fontsize=12, fontweight='bold')
rows = [('n_mlp 8192 · 7 qubits', 8192, 'OK'), ('n_mlp 16258 · 6 qubits', 16258, 'OK'),
        ('n_mlp 32768 · 5 qubits', 32768, 'FAIL'), ('n_mlp 65536 · 4 qubits', 65536, 'FAIL')]
UP = 12000
for k, (lab, nm, res) in enumerate(rows):
    y = 3 - k; s = status(256000, 2048, nm, UP)
    idx = np.flatnonzero(np.diff(s)) + 1; st = np.r_[0, idx]; en = np.r_[idx, len(s)]
    for a, b in zip(st, en):
        ax.add_patch(Rectangle((a, y + 0.15), b - a, 0.6, color=COL[s[a]], lw=0))
for tid, name in [(1, '<eos>'), (573, 'the'), (954, '.'), (1688, ','), (576, 'of')]:
    ax.axvline(tid, color='k', lw=0.7, ls=':')
ax.text(60, 4.05, '<eos> 1', fontsize=8); ax.text(620, 4.35, 'the/to/in/of/and 573–578', fontsize=8)
ax.text(1000, 3.8, '“.” 954', fontsize=8, rotation=0); ax.text(1730, 4.05, '“,” 1688', fontsize=8)
ax.set_xlim(0, UP); ax.set_ylim(-0.1, 4.6); ax.set_yticks([3.45 - k for k in range(4)]); ax.set_yticklabels([l + ('  ✗' if r == 'FAIL' else '  ✓') for l, _, r in rows], fontsize=10)
[t.set_color('#b00020') for t, (_, _, r) in zip(ax.get_yticklabels(), rows) if r == 'FAIL']; ax.set_xlabel('token id')
ax.legend(handles=[Patch(color=COL[FREE], label='own row'), Patch(color=COL[TOB], label='tied to B / padding'),
                   Patch(color=COL[TOA], label="copy of another token's row")], loc='upper right', bbox_to_anchor=(1, -0.12), ncol=3, fontsize=8)

# (c) scatter
ax = fig.add_subplot(gs[1, 0])
ax.set_title('(c) Share of real-word targets on copied rows vs. EQPA − QPA test PPL', loc='left', fontsize=12,
             fontweight='bold')
gem = [(1024, 41.2, 1.4555 - 1.4578), (4096, 41.2, 1.4394 - 1.4377), (8192, 41.2, 1.4302 - 1.4332),
       (16258, 45.9, 1.4285 - 1.4292), (32768, 84.9, 1.4475 - 1.4286), (65536, 95.1, 1.4640 - 1.4287)]
gpt = [(256, 1.6126 - 1.6239), (512, 1.6070 - 1.6017), (1024, 1.5922 - 1.5888), (2048, 1.5846 - 1.5851),
       (4096, 1.5714 - 1.5771), (8192, 1.5664 - 1.5702)]
zero = [(16258, 1.4279 - 1.4292), (32768, 1.4286 - 1.4286), (65536, 1.4275 - 1.4287)]
ax.axhline(0, color='grey', lw=0.8)
ax.scatter([11.1 + 0.6 * k for k in range(6)], [d for _, d in gpt], s=60, c='#1f77b4', label='GPT-2 EQPA |+⟩ (all n)')
for nm, x, d in gem:
    ax.scatter(x, d, s=80, c='#e8590c' if d > 0.01 else '#2a9d8f', edgecolor='k', zorder=3)
    if nm in (16258, 32768, 65536): ax.annotate('n_mlp %d' % nm, (x, d), textcoords='offset points', xytext=(6, 6), fontsize=8)
ax.annotate('n_mlp 1024 / 4096 / 8192', (41.2, -0.0031), textcoords='offset points', xytext=(-20, -18), fontsize=8)
ax.scatter([], [], s=80, c='#2a9d8f', edgecolor='k', label='Gemma EQPA |+⟩, OK')
ax.scatter([], [], s=80, c='#e8590c', edgecolor='k', label='Gemma EQPA |+⟩, failed')
ax.scatter([0] * 3, [d for _, d in zero], s=80, marker='D', c='#9b5de5', edgecolor='k', zorder=3,
           label='Gemma EQPA |0⟩ (no mirror, nothing copied)')
ax.set_xlabel('% of non-EOS test targets whose LoRA row is a copy of another token\'s row')
ax.set_ylabel('EQPA − QPA test perplexity'); ax.set_xlim(-5, 100); ax.legend(fontsize=9, loc='upper left')
ax.text(98, 0.0, 'EQPA better ↓', ha='right', va='top', fontsize=8, color='grey')

# (d) table
ax = fig.add_subplot(gs[1, 1]); ax.axis('off')
ax.set_title('(d) n_mlp 65536 (4 qubits): the most frequent targets and the row they are forced to copy',
             loc='left', fontsize=12, fontweight='bold')
tab = [['<eos>  (id 1)', '86.8 %', '聶  (id 245761)'], ['▁the  (573)', '0.6 %', 'Korean 썼  (246333)'],
       ['▁,  (1688)', '0.5 %', 'private-use char  (247448)'], ['▁.  (954)', '0.4 %', '霰  (246714)'],
       ['▁of  (576)', '0.3 %', 'Lao char  (246336)'], ['▁and  (578)', '0.3 %', 'Ethiopic char  (246338)'],
       ['▁to  (577)', '0.2 %', 'Tibetan char  (246337)']]
t = ax.table(cellText=tab, colLabels=['frequent target', 'share of targets', 'row copied from'],
             loc='upper center', cellLoc='left', colWidths=[0.3, 0.2, 0.45])
t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.6)
ax.text(0.0, 0.18, 'At 5 qubits it is the same story for ids 0–2047; at ≥ 6 qubits all of these keep their own rows.\n'
        'GPT-2 never ties its frequent words (ids < 14k are free). Its EOS is tied (to “precision”) and\n'
        'that is harmless: an equal logit boost to another token does not change EOS\'s odds against it.\n'
        'The damage comes from the ~85–95 % of real-word targets whose rows are no longer their own.',
        fontsize=9.5, va='top', transform=ax.transAxes)
fig.suptitle('Why EQPA |+⟩ⁿ fails on Gemma at 5 and 4 qubits: the mirror tie copies frequent-word LoRA rows onto rare tokens',
             fontsize=14, fontweight='bold')
fig.savefig('figures/eqpa_tie_explained.png', dpi=150, bbox_inches='tight')
