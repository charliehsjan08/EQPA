# EQPA v2: E1 circuit + MLP sharing (Fig. 2, GPT-2 and gemma-2-2b)

## 2026-12-08: gemma-2-2b switched to r = 16

`gemma-2-2b/` now runs EQPA v2 with **r = 16** (the best rank in the rank sweep), with 6 values of n_mlp for each of s = 0.75 and s = 0 (12 rows in `sweep.tsv`), plotted as two figures `v2-r16s0.75_…` and `v2-r16s0_…`. Steps are in `gemma-2-2b/README_JOB.md`. The tables below describe the original r = 4, s = 0.5 version (its results are still in `gemma-2-2b/results/`).

EQPA v2 = our EQPA (the authors' QPA with the circuit replaced by E1: |+⟩ⁿ, L × [open-chain RZZ → RX]),
with the dense mapping MLP replaced by our teammate Ian's (2026-11-25 version) **even/odd sharing mapper**.
**Temperature is not ported.** The original EQPA (`../eqpa_fig2/`) is left completely unchanged.

```
eqpa_v2/
├── README.md                ← this file
├── gpt2/                    Fig. 2 GPT-2 panel: EQPA v2 × 6 values of n_mlp (256 … 8192)
└── gemma-2-2b/              Fig. 2 Gemma panel: EQPA v2 × 6 values of n_mlp (1024 … 65536)
    ├── README_JOB.md        Nano4 steps (commands ready to paste)
    ├── qpa_src/eqpa_v2_lora.py   copy of eqpa_lora.py with only QT_HyperNet replaced (see comments in the file)
    ├── src/train.py         v1's train.py + 2 edits marked "EQPA v2 edit"
    ├── run.py  sweep.tsv  job_quick.sbatch  job_pack.sbatch  setup.sh
    ├── tools/check_v2.py    self-test of parameter counts, symmetry relations and gradients (run by the quick test)
    ├── tools/plot_fig2_v2.py  plotting: LoRA/QPA from the old results in baseline/, EQPA from the new v2 results
    ├── baseline/            old LoRA + QPA results (CSVs copied from results\fig2_main\, not re-run)
    └── logs/
```

## Design decisions

| Item | Decision | Reason |
| --- | --- | --- |
| sharing ratio s | **0.5** (the `sharing` column in sweep.tsv, can be changed) | s = 1.0 (Ian's default) is an exact mirror tie (z_i = z_ī) and does not fix the problem; only s = 0.5 gives E ± O. |
| Other settings | Identical to v1 | GPT-2: 3 epochs, dropout 0.05, fp16; gemma-2-2b: 5 epochs, dropout 0.0, bf16; both LR 1e-5, batch 1, seed 2025, L = 8, rank 4. |
| Evaluation | Our usual approach (A/B regenerated on every forward pass) | The sharing mapper is deterministic, so this gives exactly the same result as Ian's "fixed A/B"; it is also consistent with the baseline. |
| LoRA, QPA | Not re-run | The plot uses the old results in baseline/. |
| Figures | Same titles and legends as the old figures, **no v2 label** | File names carry `_v2`: `fig2_gpt2_eqpa_v2.png/.pdf`, `fig2_gemma-2-2b_eqpa_v2.png/.pdf`, `*_results_v2.csv`. |

## Checks done (cloud container, CPU torch 2.15 + TorchQuantum 0.1.7)

- After loading the same weights, `eqpa_v2_lora.py` and Ian's `lora_models.py` (`--sharing s`) produce **exactly the same** weights (max difference 0.0), tested for s = 0, 0.5, 1 with two values of n_mlp each for GPT-2 and gemma-2-2b.
- For both panels, the parameter counts for every n_mlp × s ∈ {0, 0.5, 1} match the precomputed values; every trainable tensor gets a gradient; `tools/check_v2.py` passes.
- `tools/plot_fig2_v2.py` was run on fake data and writes the correct file names.
- No GPU training was done there (all training runs on Nano4).

## EQPA v2 parameter counts (s = 0.5) vs v1

| GPT-2 n_mlp | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EQPA v1 | 47,320 | 55,720 | 72,568 | 106,312 | 173,848 | 308,968 |
| EQPA v2 | 28,104 | 36,504 | 53,352 | 87,096 | 154,632 | 289,752 |

| gemma-2-2b n_mlp | 1024 | 4096 | 8192 | 16258 | 32768 | 65536 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EQPA v1 | 72,664 | 173,944 | 309,064 | 575,194 | 1,119,976 | 2,201,272 |
| EQPA v2 | 53,448 | 154,728 | 289,848 | 555,978 | 1,100,760 | 2,182,056 |

Every n_mlp has 19,216 fewer parameters (all in the mapping MLP; fc1 is unchanged), so the whole EQPA curve shifts to the left in the figure.
