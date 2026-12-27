# Fig. 2 (left) reproduction + EQPA on NCHC Nano4

**Goal.** Rerun the left panel of Fig. 2 in arXiv:2410.09846v2 (GPT-2, WikiText-2, test perplexity against
trainable parameters) for three groups, and plot them together:

| Group | What changes | Points | Sweep rows |
|---|---|---|---|
| LoRA | rank r ∈ {1, 2, 4, 8, 16, 32} | 6 | 0–5 |
| QPA-LoRA (authors, RY+CNOT) | rank 4, chunk n_mlp ∈ {256, 512, 1024, 2048, 4096, 8192} | 6 | 6–11 |
| EQPA-LoRA (ours, E1 = RZZ+RX) | same as QPA, only the circuit differs | 6 | 12–17 |

All other settings follow the paper (Table 4) and the earlier LoRA job: lm_head only, α = 2r, dropout 0.05,
LR 1e-5 with linear decay, no warmup, batch 1, 3 epochs, sequence length 512, seed 2025, L = 8.

## What is in this folder

| Path | What it is |
|---|---|
| `qpa_src/qpa_lora.py` | the authors' file, byte-identical to GitHub `CYLphysics/QPA` @ f98604f |
| `qpa_src/eqpa_lora.py` | the same file with only `class QLayer` changed (plus one import) |
| `src/train.py` | the LoRA job's `train.py` with one edit: the parameter-count check accepts the new circuit |
| `run.py` | one entry point: `--quick`, `--method/--rank/--chunk`, or `--task N` (row of `sweep.tsv`) |
| `tools/check_circuits.py` | circuit self-test (gate conventions vs numpy, parameter counts vs paper Table 8, Z2 symmetry, gradients) |
| `tools/plot_fig2_left.py` | makes `outputs/fig2_gpt2_eqpa_v1.png/.pdf` and `outputs/fig2_gpt2_results_v1.csv` |
| `setup.sh` | makes conda env `qpa39` (clone of `lora39` + TorchQuantum 0.1.7 + Qiskit 0.45) |
| `job_quick.sbatch`, `job_sweep.sbatch` | Slurm scripts (account <NANO4_ACCOUNT>) |
| `data/` | WikiText-2 and the GPT-2 tokenizer; the 548 MB weights are copied from the LoRA job or downloaded |

The EQPA circuit: start in |+⟩ⁿ, then 8 × [RZZ on the n−1 open-chain bonds, then RX on every qubit], all angles
independent, so (2n−1)·8 quantum parameters instead of n·8. Readout, post-processing, MLP and everything classical
are unchanged. With |+⟩ⁿ input every gate commutes with P = X^⊗n, so p_i = p_{2ⁿ−1−i}.

## Steps (Charlie runs these; paste the outputs back)

**1. Copy to Nano4** (Windows cmd, on the PC):

```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_fig2\v1"
scp -P 2222 -r gpt2 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_fig2/
```

**2. Set up and run the quick test** (log in with `ssh <NANO4_USER>@nano4.nchc.org.tw`, then):

```
cd ~/work/eqpa_fig2
bash setup.sh
sbatch job_quick.sbatch
```

When `squeue -u $USER` no longer lists it (about 15 min), paste back:

```
tail -n 80 slurm_quick_*.log
```

It should end with `CIRCUIT CHECK: PASS` earlier in the log and a `QUICK TEST REPORT` with `"status": "PASS"`
and `projected_full_run_hours` for each method.

**3. Full sweep** (only after the quick test passes and the time limit is set from its projections):

```
sbatch job_sweep.sbatch
```

18 array tasks, at most 6 at once. A task that runs out of time keeps its finished epochs; resubmitting the
same task (`sbatch --array=<id> job_sweep.sbatch`) resumes it. Monitor with `squeue -u $USER` and
`tail -n 5 slurm_sweep_*_<id>.log`.

**4. Plot and bring back the results:**

```
python tools/plot_fig2_left.py
tar czf eqpa_results.tgz outputs/*/summary.json outputs/*/run_config.json outputs/*/epoch_metrics.json outputs/fig2_gpt2_* slurm_*.log
```

then, in Windows cmd on the PC:

```
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_fig2/eqpa_results.tgz .
```

## Resources

* 1 GPU per task; batch size 1, so more GPUs do not help. Peak GPU memory for the LoRA run was 1.2 GB.
* LoRA rank 4 took 17 min 38 s on an H200. QPA is about 3× slower per update in the paper (App. I).
  The quick test prints the real projection for QPA/EQPA at n_mlp 256 (slowest, 10 qubits) and 2048.
* Disk: a few MB per run, up to ~80 MB for LoRA r32 (adapter + 3 checkpoints), plus 0.6 GB for the weights.
