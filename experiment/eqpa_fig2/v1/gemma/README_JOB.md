# Fig. 2, second panel (Gemma) + EQPA on NCHC Nano4

Same experiment as `../gpt2`, with the language model changed to Gemma: LoRA, QPA-LoRA and EQPA-LoRA
on Gemma's `lm_head`, WikiText-2, test perplexity against trainable parameters.

**Model: `google/gemma-2b`.** The paper's text says Gemma-2, but every Gemma parameter count it prints
(Table 9: LoRA r=1 has 258,048 = 256,000 + 2,048 per rank; QPA 72,592 … 2,201,248) only fits a hidden size
of 2048, which is `google/gemma-2b`. (`google/gemma-2-2b` has hidden size 2304.) Charlie chose gemma-2b on
2026-11-18. `tools/check_circuits.py` re-checks all six QPA counts against Table 9 before any training.

**Code source.** The authors' public repository (GitHub `CYLphysics/QPA`) only contains the GPT-2 script;
there is no Gemma script. So this folder reuses the GPT-2 pipeline with the smallest Gemma changes:

| Path | What it is |
|---|---|
| `qpa_src/qpa_lora.py` | the authors' file, byte-identical (same as `../gpt2/qpa_src/`) |
| `qpa_src/eqpa_lora.py` | the same file with only `class QLayer` changed (E1: RZZ + RX, \|+⟩ⁿ input) |
| `src/train.py` | `../gpt2/src/train.py` plus four marked "GEMMA edit" changes: Auto classes; `--amp-dtype` (default bf16); QPA dropout follows `--dropout`; GPT-2-only parameter check skipped |
| `run.py` | entry point: `--quick`, `--task N [--gpu G]` (row N of `sweep.tsv`) |
| `sweep.tsv` | 18 rows: LoRA r ∈ {1,2,4,8,16,32}; QPA and EQPA at rank 4, n_mlp ∈ {1024, 4096, 8192, 16258, 32768, 65536} |
| `job_quick.sbatch` | 1 GPU, ≤1 h: circuit + parameter-count check, 3 smoke runs, resume check |
| `job_pack.sbatch` | 2 GPUs, 6 rows at once (3 per GPU), ≤36 h; the sweep is 3 of these |
| `tools/plot_fig2_gemma.py` | writes `outputs/fig2_gemma-2b_eqpa_v1.png/.pdf` and `outputs/fig2_gemma-2b_results_v1.csv` |
| `setup.sh` | `.venv` (lora39 + transformers 4.44.2 + TorchQuantum 0.1.7) and the Gemma download |
| `data/wikitext-2-raw-v1/` | the same dataset files as the GPT-2 run; `data/gemma-2b/` is filled by `setup.sh` |
| `logs/` | Slurm and per-run logs |

Settings (paper Table 4, Gemma column): 5 epochs, dropout 0.0, LR 1e-5 linear decay, no warmup, batch 1,
α = 2r, L = 8, sequence length 512, eval batch 2, seed 2025, padding with EOS counted in the loss (as in the
GPT-2 runs). Training precision is bf16 autocast (Gemma's native type; fp16 can overflow in Gemma); the
authors' Gemma precision is not published.

## Before you start (once, in a browser)

1. Log in at huggingface.co and accept the Gemma licence on the `google/gemma-2b` model page.
2. Create a **read** token at huggingface.co → Settings → Access Tokens. Keep it private; it is typed into
   the terminal only and never saved in any file.

## Steps on Nano4

```
cd ~/work/eqpa_fig2/gemma
read -s -p "HF token: " HF_TOKEN; export HF_TOKEN; echo
bash setup.sh 2>&1 | tee logs/setup.log | tail -n 25
unset HF_TOKEN
Q=$(sbatch --parsable job_quick.sbatch); echo quick=$Q
sbatch --dependency=afterok:$Q job_pack.sbatch 0 1 6 7 12 13
sbatch --dependency=afterok:$Q job_pack.sbatch 2 3 8 9 14 15
sbatch --dependency=afterok:$Q job_pack.sbatch 4 5 10 11 16 17
```

Check: `squeue -u $USER`, `grep -A25 "QUICK TEST REPORT" logs/slurm_quick_*.log`,
`for f in logs/task_*.log; do echo "$f: $(grep -o 'Epoch [0-9]/5.\{0,70\}' $f | tail -1)"; done`.

When the queue is empty:

```
source .venv/bin/activate
python tools/plot_fig2_gemma.py
tar czf gemma_results.tgz outputs/*/summary.json outputs/*/run_config.json outputs/*/epoch_metrics.json outputs/fig2_gemma-2b_* logs
```

and on the PC (Windows cmd):

```
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_fig2/gemma/gemma_results.tgz "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_fig2\v1\gemma\results"
```

## Resources (estimate; the quick test prints real projections)

* 3 jobs × 2 H200 GPUs. The paper's Gemma runs took 1.0–1.1 h (LoRA) and 2.3–3.9 h (QPA) each on one
  GPU; EQPA was ~1.3× QPA's time on GPT-2. With 3 runs sharing a GPU, expect roughly 10–20 h per pack,
  i.e. ≈ 60–120 GPU-hours in total.
* GPU memory: ~15 GB per run (Gemma in FP32 weights), ~45 GB per GPU.
* Disk: ~5 GB model + ~3 GB checkpoints.
