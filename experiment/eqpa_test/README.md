# eqpa_test: v1 (without Sharing) + warm-up + cosine LR schedule

Copied from `experiment\eqpa_fig2\v1\gpt2` and `experiment\eqpa_fig2\v1\gemma-2-2b` (v1, EQPA without Sharing);
**only the LR schedule is changed**: the original is linear decay with 0 warm-up; here it is a linear warm-up (3% or 10% of all updates) followed by cosine decay to 0.
All other settings (peak LR 1e-5, epochs, dropout, batch, seed, circuit, MLP) are the same as v1.

## Source of the LR schedule (Ian's code)

Both `From IAN\20261123-Ian\experiments.py` (at the repository root) and `20261125-Ian\experiments.py` have
`--lr-schedule {linear,cosine}` (default linear) and `--warmup-ratio` (default CPT 0.03, IFT 0.10),
with `COSINE_WARMUP_RATIOS = {'cpt': 0.03, 'ift': 0.10}`. The formula (Block 11 of the 20261125 version):
warm-up steps = max(1, round(ratio × total_steps)); the LR rises linearly to the peak, then decays to 0 as 0.5·(1+cos(π·progress)).
The cosine branch in `src/train.py` copies this formula line by line (marked `eqpa_test edit`).

## What changed

| File | Change |
|---|---|
| `src/train.py` | Adds `--lr-schedule` and `--warmup-ratio`; the cosine branch = Ian's formula; `lr_schedule` and `warmup_ratio` are written to run_config and the resume signature, and `lr_warmup_steps` records the actual number of warm-up steps. The default is still linear (without these arguments it behaves exactly like v1). |
| `run.py` | Every run gets `--lr-schedule cosine --warmup-ratio 0.03/0.10`; output goes to `outputs/w3/` or `outputs/w10/`; the GPT-2 version also has `--gpu` (for multi-GPU packing). |
| `sweep.tsv` | Extra column `warmup`: rows 0–17 = 3%, rows 18–35 = 10% (18 runs each: LoRA r1–32, QPA, EQPA). The Gemma sweep leaves out the optional EQPA \|0⟩ⁿ run. |
| `job_pack.sbatch` | One job = one figure (the 18 runs of one warm-up setting). GPT-2 uses 3 GPUs (6 runs per GPU), Gemma uses 6 GPUs (3 runs per GPU). |
| `setup.sh`, `job_*.sbatch` | Reuse the v1 env: `PATH=~/work/eqpa_fig2/<model>/.venv/bin` + `PYTHONPATH=.../torchquantum`, without `source activate`; `data` is a symlink to v1. |
| `tools/plot_fig2_cosine.py` | Draws two figures, `v1-cos3_fig2_<model>_eqpa.png/.pdf` and `v1-cos10_...`, plus the CSV `v1-cos3_fig2_<model>_results.csv`. Titles such as `GPT-2, Wikitext-2, without Sharing, 3%`. |
| `_unused_from_v1/` | Files from v1 that are not used here. |

LoRA and QPA are also re-run with the new schedule, so all three curves in a figure use the same schedule.

## Nano4 steps

1. Upload (Windows cmd on the PC):
```
cd /d "<repo>\experiment"
scp -P 2222 -r eqpa_test <NANO4_USER>@nano4.nchc.org.tw:~/work/
```
2. Nano4 (`ssh -p 22 <NANO4_USER>@nano4.nchc.org.tw`):
```
cd ~/work/eqpa_test/gpt2 && bash setup.sh
Q1=$(sbatch --parsable job_quick.sbatch); echo quick_gpt2=$Q1
sbatch --dependency=afterok:$Q1 job_pack.sbatch 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17
sbatch --dependency=afterok:$Q1 job_pack.sbatch 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35

cd ~/work/eqpa_test/gemma-2-2b && bash setup.sh
Q2=$(sbatch --parsable job_quick.sbatch); echo quick_gemma=$Q2
sbatch --dependency=afterok:$Q2 job_pack.sbatch 0 1 2 3 4 5 11 10 9 8 7 6 12 13 14 15 16 17
sbatch --dependency=afterok:$Q2 job_pack.sbatch 18 19 20 21 22 23 29 28 27 26 25 24 30 31 32 33 34 35
squeue -u $USER
```
6 jobs in total (≤ 9 queued). After the quick tests finish, the 4 packs run at the same time (= the limit of 4 running jobs), 3+3+6+6 = 18 GPUs in total.

Check progress:
```
grep -A25 "QUICK TEST REPORT" ~/work/eqpa_test/*/logs/slurm_quick_*.log
cd ~/work/eqpa_test/gpt2 && for f in logs/task_*.log; do echo "$f: $(grep -o 'Epoch [0-9]/[0-9].\{0,40\}' $f | tail -1)"; done
```
3. When everything is done (Nano4, once in each model folder):
```
cd ~/work/eqpa_test/gpt2
export PATH=$HOME/work/eqpa_fig2/gpt2/.venv/bin:$PATH
python tools/plot_fig2_cosine.py
tar czf gpt2_cos_results.tgz outputs/w*/*/summary.json outputs/w*/*/run_config.json outputs/w*/*/epoch_metrics.json outputs/v1-cos* logs
```
(For Gemma, replace `gpt2` with `gemma-2-2b`; the archive is `gemma-2-2b_cos_results.tgz`.)
4. Download (Windows cmd on the PC):
```
cd /d "<repo>\experiment\eqpa_test"
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/gpt2/gpt2_cos_results.tgz gpt2\
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/gemma-2-2b/gemma-2-2b_cos_results.tgz gemma-2-2b\
```

## Expected run time
GPT-2 with 6 runs per GPU takes about 12 hours, as in v1; Gemma with 3 runs per GPU takes about 10–16 hours, as in v1 (limit 36 h).
With all four packs running at the same time, the whole batch takes half a day to a day, depending on the queue (the 8gpus partition allows only 64 GPUs in use across the whole cluster).
