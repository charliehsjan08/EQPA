# EQPA v2 — Fig. 2 gemma-2-2b panel, rank r = 16 (changed 2026-12-08): Nano4 steps

Since 2026-12-08 this package runs **r = 16** (the best rank for gemma-2-2b in eqpa_test\rank_sweep), with two sharing values:
- `sweep.tsv` rows 0–5: s = 0.75 × n_mlp 1024, 4096, 8192, 16258, 32768, 65536
- `sweep.tsv` rows 6–11: s = 0 × the same 6 values of n_mlp

All other settings are unchanged (5 epochs, dropout 0.0, LR 1e-5 linear, batch 1, seed 2025, bf16, L = 8).
LoRA (r = 1–32) and QPA (r = 4, the paper's setting) are not re-run; the plot uses `baseline/`.
Run folder names carry `_r16` (e.g. `outputs/eqpa_v2_s0_n1024_r16`), so the old r = 4, s = 0.5 results on Nano4 are not overwritten.
With r = 16 there are 2 more qubits than with r = 4: n_mlp 1024 → 12 qubits … 65536 → 6 qubits.

## 1. Upload (Windows cmd on the PC, changed files only)

```
cd /d "<repo>\experiment\eqpa_fig2\v2_sharing\gemma-2-2b"
scp -P 2222 run.py sweep.tsv job_pack.sbatch job_quick.sbatch setup.sh README_JOB.md <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_v2/gemma-2-2b/
scp -P 2222 tools/plot_fig2_v2.py <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_v2/gemma-2-2b/tools/
```

(If `~/work/eqpa_v2/gemma-2-2b` no longer exists on Nano4, upload the whole package instead: `cd /d` to `...\v2_sharing`, run `scp -P 2222 -r gemma-2-2b <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_v2/`, then run `bash setup.sh` on Nano4.)

## 2. On Nano4 (after logging in with ssh)

```
cd ~/work/eqpa_v2/gemma-2-2b
mkdir -p logs outputs/eqpa_v2_s0.75_n8192_r16
cp ~/work/eqpa_test/rank_sweep/gemma-2-2b/outputs/eqpa_v2_s0.75_n8192_r16/*.json outputs/eqpa_v2_s0.75_n8192_r16/
Q=$(sbatch --parsable job_quick.sbatch); echo quick=$Q
sbatch --dependency=afterok:$Q job_pack.sbatch 0 1 3 4 5
sbatch --dependency=afterok:$Q job_pack.sbatch 6 7 8 9 10 11
```

- Lines 2–3: the point s = 0.75, n_mlp 8192, r = 16 was already run in the rank sweep (same code, PPL 1.4217) and is reused, so the first pack skips row 2.
  If `cp` says the files are missing, change the first pack to `0 1 2 3 4 5`.
- Each pack uses 2 GPUs with 3 runs per GPU, account <NANO4_ACCOUNT>, limit 36 hours. With r = 4 each run took about 7–11 hours (3 at the same time); r = 16 has 2 more qubits, so expect 12–20 hours per pack. The quick test's `projected_full_run_hours` gives a better estimate.
- 3 jobs in total (quick + 2 packs), within the per-user limit of 4 running / 9 queued.

Check progress:
```
squeue -u $USER
grep -A25 "QUICK TEST REPORT" logs/slurm_quick_*.log
for f in logs/task_*.log; do echo "$f: $(grep -o 'Epoch [0-9]/5.\{0,40\}' $f | tail -1)"; done
```
If a pack is cut off by the 36-hour limit, resubmit the same sbatch line (it resumes from the last completed epoch and skips finished runs).

## 3. When done (Nano4)

```
cd ~/work/eqpa_v2/gemma-2-2b
tar czf gemma-2-2b_eqpa_v2_r16_results.tgz outputs/eqpa_v2_*_r16/summary.json outputs/eqpa_v2_*_r16/run_config.json outputs/eqpa_v2_*_r16/epoch_metrics.json logs
```

## 4. Download (Windows cmd on the PC)

```
cd /d "<repo>\experiment\eqpa_fig2\v2_sharing\gemma-2-2b"
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_v2/gemma-2-2b/gemma-2-2b_eqpa_v2_r16_results.tgz results\
```

## 5. Plot (PC or Nano4, only matplotlib needed)

```
python tools/plot_fig2_v2.py results/outputs --out ../../../../figures/fig2_main --csv-out ../../../../results/fig2_main
```

This produces two figures (one per s):
- `v2-r16s0.75_fig2_gemma-2-2b_eqpa.png/.pdf` + `v2-r16s0.75_fig2_gemma-2-2b_results.csv`
- `v2-r16s0_fig2_gemma-2-2b_eqpa.png/.pdf` + `v2-r16s0_fig2_gemma-2-2b_results.csv`

Only EQPA runs with r = 16 and the matching s are plotted; the old r = 4, s = 0.5 figure (`v2_fig2_gemma-2-2b_eqpa.*`) is not overwritten.
