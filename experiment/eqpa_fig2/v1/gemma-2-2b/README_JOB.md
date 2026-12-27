# Fig. 2, Gemma panel rerun on google/gemma-2-2b (+ optional EQPA |0⟩ⁿ)

This is the same experiment as `../gemma` (LoRA, QPA-LoRA and EQPA-LoRA on the `lm_head`, with
WikiText-2 test perplexity plotted against trainable parameters). Only the model is different:
**`google/gemma-2-2b`** (hidden size 2304) replaces `google/gemma-2b`.

Why: in `../../fig2_gemma_check`, LoRA r4 scored 1.4188 on gemma-2-2b against 1.4314 on gemma-2b.
The paper's value is about 1.418, so gemma-2-2b is the model the authors trained. Their Table 9 LoRA
counts (r × 258,048) assume hidden size 2048, so on gemma-2-2b our LoRA counts are r × 258,304. The QPA
and EQPA counts are unchanged, because the hypernetwork size does not depend on H. The qubit count per
n_mlp is also unchanged.

| Path | What changed compared with `../gemma` |
|---|---|
| `run.py` | `MODEL = data/gemma-2-2b`; adds method `eqpa0` |
| `qpa_src/` | `qpa_lora.py` and `eqpa_lora.py` are byte-identical; `eqpa_zero_lora.py` differs from `eqpa_lora.py` only in `init_state = "zero"` |
| `src/train.py` | byte-identical |
| `sweep.tsv` | rows 0–17 are the same 18 runs as before; **rows 18–23 (optional) are EQPA \|0⟩ⁿ** at the same 6 n_mlp values |
| `tools/check_circuits.py` | rank-4 weight count 1,033,216; QPA counts are checked against the code's formula 38,400 + 40n + 33·n_mlp (these equal Table 9) |
| `tools/plot_fig2_gemma.py` | title says gemma-2-2b; plots EQPA \|0⟩ⁿ as a fourth curve when those runs exist |
| `setup.sh` | links `data/gemma-2-2b` to `~/work/fig2_gemma_check/data/gemma-2-2b`, so no download or token is needed |

Settings are identical to `../gemma`: 5 epochs, dropout 0.0, LR 1e-5 with linear decay, batch 1, α = 2r,
L = 8, sequence length 512, seed 2025, bf16 autocast, and EOS padding counted in the loss.

Expected from `fig2_gemma_check/tools/tie_analysis.py`: the mirror-tie layout for gemma-2-2b is the
same as for gemma-2b. At n_mlp 32768 and 65536, ids 0 onward (EOS, "the", …) are tied to tail tokens,
so EQPA |+⟩ⁿ should fail there again and EQPA |0⟩ⁿ should not.

## Steps

On the PC (Windows cmd):
```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_fig2\v1"
scp -P 2222 -r gemma-2-2b <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_fig2/gemma-2-2b
```
On Nano4:
```
cd ~/work/eqpa_fig2/gemma-2-2b
bash setup.sh 2>&1 | tee logs/setup.log | tail -n 15
Q=$(sbatch --parsable job_quick.sbatch); echo quick=$Q
sbatch --dependency=afterok:$Q job_pack.sbatch 0 6 12 18 1 7
sbatch --dependency=afterok:$Q job_pack.sbatch 13 19 2 8 14 20
sbatch --dependency=afterok:$Q job_pack.sbatch 3 9 15 21 4 10
sbatch --dependency=afterok:$Q job_pack.sbatch 16 22 5 11 17 23
```
That is 4 packs × 2 GPUs × 6 rows. They fit Nano4's limit of 4 running jobs, because the quick test
finishes first. To skip the optional |0⟩ⁿ rows, leave 18–23 out of the lists.

Check progress: `squeue -u $USER`, `grep -A25 "QUICK TEST REPORT" logs/slurm_quick_*.log`,
`for f in logs/task_*.log; do echo "$f: $(grep -o 'Epoch [0-9]/5.\{0,40\}' $f | tail -1)"; done`.

When the queue is empty:
```
source .venv/bin/activate
python tools/plot_fig2_gemma.py
tar czf gemma2_results.tgz outputs/*/summary.json outputs/*/run_config.json outputs/*/epoch_metrics.json outputs/fig2_gemma-2-2b_* logs
```
On the PC:
```
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_fig2/gemma-2-2b/gemma2_results.tgz "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_fig2\v1\gemma-2-2b\results"
```

## Resources (estimate)

* 4 jobs × 2 H200 GPUs, with 3 runs per GPU. In the check run, gemma-2-2b took 3.7 h for LoRA r4 and
  5 to 7 h per EQPA run while sharing a GPU, so expect roughly 10 to 16 h per pack.
* GPU memory: about 20 to 25 GB per run, so about 75 GB per GPU.
* Disk: no new model download (it is linked), plus about 3 GB of checkpoints.
