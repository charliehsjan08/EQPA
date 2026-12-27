# fig2_gemma_check: three checks on the Gemma panel of Fig. 2

This folder stands on its own. It has its own code copy, `.venv`, outputs and logs, and it does not
touch `../eqpa_fig2`. The training settings match the Gemma panel exactly: lm_head LoRA rank 4,
WikiText-2, 5 epochs, dropout 0.0, LR 1e-5 with linear decay, batch 1, α = 2r, L = 8, sequence length
512, bf16 autocast, EOS padding counted in the loss.

| Row | Run (`outputs/<name>`) | Question | Compared with (Gemma panel) |
|---|---|---|---|
| 0 | `lora_r4_gemma2-2b`: LoRA r4 on **google/gemma-2-2b** | Q1: is the positive PPL bias versus the paper caused by using gemma-2b? | LoRA r4 on gemma-2b: 1.4314 |
| 1 | `eqpa0_n16258`: EQPA, **\|0⟩ⁿ input**, 6 qubits | Q2: does removing the \|+⟩ mirror tie change EQPA? | EQPA \|+⟩ 1.4285, QPA 1.4292 |
| 2 | `eqpa0_n32768`: EQPA, **\|0⟩ⁿ input**, 5 qubits | Q2 | EQPA \|+⟩ 1.4475, QPA 1.4286 |
| 3 | `eqpa0_n65536`: EQPA, **\|0⟩ⁿ input**, 4 qubits | Q2 | EQPA \|+⟩ 1.4640, QPA 1.4287 |
| 4 | `eqpa_n65536_seed2026`: EQPA \|+⟩ⁿ, 4 qubits, **seed 2026** | Q3: was the bad 65536 point bad luck with the seed? | seed 2025: 1.4640 |
| 5 | `qpa_n4096_g2_fp32`: QPA n4096 on gemma-2-2b, **fp32 training** | Q4 (added 2026-11-20): why is our QPA about 0.016 above the paper's 1.417? | panel run on gemma-2-2b with bf16 and dropout 0.0: 1.4333 |
| 6 | `qpa_n4096_g2_drop05`: same, **dropout 0.05** (the value hard-coded in the authors' `qpa_lora.py`) | Q4 | 1.4333 |
| 7 | `qpa_n4096_g2_fp32_drop05`: both | Q4 | 1.4333 |
| 8–10 | `qpa_n4096_g2_lr{3e-5,1e-4,3e-4}`: QPA n4096 on gemma-2-2b, bf16, dropout 0.0, **LR 3e-5 / 1e-4 / 3e-4** | Q5 (added 2026-11-20): is QPA's underfitting (train loss above LoRA) just too small an LR? | LR 1e-5: 1.4333 |

Notes:

* **gemma-2-2b**: hidden size 2304, so LoRA r4 has 4 × (256,000 + 2,304) = 1,033,216 parameters. The
  paper's Table 9 lists 1,032,192, which is the gemma-2b count.
* **|0⟩ⁿ input**: same gates and same parameter count as EQPA. The gates still commute with X^⊗n,
  but |0⟩ⁿ is not an eigenstate of X^⊗n, so p_i ≠ p_{2ⁿ−1−i} and all 2ⁿ values can differ.
* **The seed** changes the circuit and MLP initialisation, the training-data order, and the random
  bit labels.

## Files

| Path | What it is |
|---|---|
| `sweep.tsv` | the 5 rows above (name, model, circuit file, n_mlp, seed) |
| `run.py` | entry point: `--quick` or `--task N [--gpu G]` |
| `src/train.py` | byte-identical to `../eqpa_fig2/gemma/src/train.py` |
| `qpa_src/eqpa_lora.py` | byte-identical to the Gemma panel's EQPA file (\|+⟩ⁿ) |
| `qpa_src/eqpa_zero_lora.py` | the same file, with one line changed: `init_state = "zero"` |
| `tools/check_circuits.py` | checks both circuits against numpy, the parameter counts, that the \|+⟩ tie holds, and that the \|0⟩ tie is broken |
| `tools/compare.py` | prints per-epoch test PPL of the new runs next to the panel runs (no files written) |
| `setup.sh` | `.venv` (lora39 + transformers 4.44.2 + TorchQuantum 0.1.7); links gemma-2b from `../eqpa_fig2/gemma/data`; downloads gemma-2-2b |
| `job_quick.sbatch` | 1 GPU, ≤1 h: circuit check + smoke runs for rows 0 and 3 |
| `job_pack.sbatch` | 2 GPUs, ≤36 h: all 5 rows at once |
| `data/wikitext-2-raw-v1/` | the same dataset files as the panel |

## Before you start (once, in a browser)

Accept the Gemma 2 licence at huggingface.co/google/gemma-2-2b, using the same account as before.
Your existing read token works, or you can make a new one.

## Steps

On the PC (Windows cmd):

```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\mirror_tie_check"
scp -P 2222 -r fig2_gemma_check <NANO4_USER>@nano4.nchc.org.tw:~/work/fig2_gemma_check
```

On Nano4:

```
cd ~/work/fig2_gemma_check
read -s -p "HF token: " T; echo; HF_TOKEN="$T" bash setup.sh 2>&1 | tee logs/setup.log | tail -n 25; unset T
Q=$(sbatch --parsable job_quick.sbatch); echo quick=$Q
sbatch --dependency=afterok:$Q job_pack.sbatch
```

To check progress: `squeue -u $USER`, `grep -A25 "QUICK TEST REPORT" logs/slurm_quick_*.log`, and
`source .venv/bin/activate; python tools/compare.py`. That last command also works mid-run, showing
the finished epochs.

When the queue is empty, paste the output of `python tools/compare.py`. To keep a copy:

```
tar czf check_results.tgz outputs/*/summary.json outputs/*/run_config.json outputs/*/epoch_metrics.json logs
```

On the PC: `scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/fig2_gemma_check/check_results.tgz "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\mirror_tie_check\fig2_gemma_check"`

## Q4 (rows 5–7) and diagnostic (a)

```
sbatch --gres=gpu:3 job_pack.sbatch 5 6 7      # one run per GPU
sbatch job_logit_gap.sbatch                    # diagnostic (a), done 2026-11-20
sbatch --gres=gpu:3 job_pack.sbatch 8 9 10     # diagnostic (c): QPA learning-rate sweep
```
`sweep.tsv` has an `extra` column, whose flags are appended after the common ones (later flags win).

## Resources (estimate)

* One job with 2 H200 GPUs. Rows 0, 2 and 4 run on GPU 0; rows 1 and 3 run on GPU 1.
* Each EQPA run took roughly 2–4 h in the panel. With 2–3 runs sharing a GPU, expect about 8–12 h of
  wall time, or 20–25 GPU-hours.
* Disk: about 10 GB for gemma-2-2b, plus about 1 GB of checkpoints.
