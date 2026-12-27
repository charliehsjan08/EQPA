# EQPA v2 — Fig. 2 gpt2 panel: Nano4 steps

Runs only EQPA v2 (sharing 0.5) for 6 values of n_mlp; see `sweep.tsv`. LoRA and QPA are not re-run; the plot uses `baseline/`.
Settings are identical to `../../eqpa_fig2/gpt2` (3 epochs).

## 1. Upload (Windows cmd on the PC; the first time, upload both panels together)

```
cd /d "<repo>\experiment\eqpa_fig2\v2_sharing"
scp -P 2222 -r gpt2 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_v2/
```

## 2. On Nano4 (after logging in with ssh)

```
cd ~/work/eqpa_v2/gpt2
bash setup.sh
Q=$(sbatch --parsable job_quick.sbatch); echo quick=$Q
sbatch --dependency=afterok:$Q job_pack.sbatch 0 1 2 3 4 5
```

`setup.sh` only creates two symlinks: `.venv` and `data` point to `~/work/eqpa_fig2/gpt2` (the v1 environment and data); nothing is downloaded.
If it says `~/work/eqpa_fig2/gpt2` is missing, set up `experiment/eqpa_fig2/v1/gpt2` there first.

Resources: the quick test uses 1 GPU; the full run is 1 job on 1 GPU (6 runs at the same time). Each v1 EQPA run took about 3 to 5 hours (6 at the same time), so the whole pack takes about 5 hours; the limit is set to 24 hours.

Check progress:
```
squeue -u $USER
grep -A25 "QUICK TEST REPORT" logs/slurm_quick_*.log
for f in logs/task_*.log; do echo "$f: $(grep -o 'Epoch [0-9]/3.\{0,40\}' $f | tail -1)"; done
```

## 3. When done (Nano4)

```
cd ~/work/eqpa_v2/gpt2
source .venv/bin/activate
python tools/plot_fig2_v2.py
tar czf gpt2_eqpa_v2_results.tgz outputs/eqpa_v2_*/summary.json outputs/eqpa_v2_*/run_config.json outputs/eqpa_v2_*/epoch_metrics.json outputs/fig2_gpt2_* logs
```

## 4. Download (Windows cmd on the PC)

```
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_v2/gpt2/gpt2_eqpa_v2_results.tgz "<repo>\experiment\eqpa_fig2\v2_sharing\gpt2\results"
```

After downloading, extract the archive and move `fig2_gpt2_eqpa_v2.png/.pdf` and `fig2_gpt2_results_v2.csv` to `figures\fig2_main\` (CSV: `results\fig2_main\`).
