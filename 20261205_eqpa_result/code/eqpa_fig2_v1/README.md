# EQPA: Fig. 2 reproductions (arXiv:2410.09846v2) with our equivariant circuit

EQPA = the authors' QPA (GitHub `CYLphysics/QPA`) with only the quantum circuit replaced:
RY + CNOT ladder → E1 (|+⟩ⁿ, then L × [RZZ on open-chain bonds → RX], independent angles; Z2-equivariant,
DLA so(2n)). Everything classical is unchanged. Circuit details: `../ANSATZ_WALKTHROUGH.md`.

```
eqpa_fig2/
├── README.md          ← this file
├── gpt2/              Fig. 2 panel 1: GPT-2   (DONE 2026-11-18, 18 runs)
│   ├── README_JOB.md      how it was run on Nano4
│   ├── qpa_src/           qpa_lora.py (authors, unchanged) + eqpa_lora.py (QLayer swapped)
│   ├── src/train.py, run.py, sweep.tsv, job_quick.sbatch, job_pack.sbatch, setup.sh, ...
│   ├── tools/             check_circuits.py, plot_fig2_left.py
│   ├── data/              WikiText-2 + GPT-2 tokenizer
│   └── results/           eqpa_results.tgz and its unpacked outputs/ (figure, CSV, per-run JSON)
├── gemma/             Fig. 2 panel 2 on google/gemma-2b   (DONE 2026-11-19, 18 runs; wrong model, see below)
    ├── README_JOB.md      what differs from gpt2/, and the Nano4 steps
    ├── qpa_src/  src/  tools/  data/  logs/
    └── run.py, sweep.tsv, job_quick.sbatch, job_pack.sbatch, setup.sh, constraints.txt
└── gemma-2-2b/        Fig. 2 panel 2 rerun on google/gemma-2-2b (the model the paper actually used) + optional EQPA |0⟩ⁿ
    └── same layout as gemma/; see README_JOB.md
```

The reason for `gemma-2-2b/` and the mirror-tie analysis of EQPA are in `../../mirror_tie_check/fig2_gemma_check/` and `../../../notes/writeup/result.md`.

On Nano4 the same layout lives under `~/work/eqpa_fig2/` (`gpt2/`, `gemma/`, `gemma-2-2b/`), each with its own `.venv`.
`gpt2/job_sweep.sbatch` (an 18-task array) was not used: Nano4 allows 9 queued / 4 running jobs per user,
so the runs were packed with `job_pack.sbatch` instead.
