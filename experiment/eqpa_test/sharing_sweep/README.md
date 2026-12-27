# eqpa_test / sharing_sweep: sharing-ratio sweep of EQPA v2 (linear LR)

Copied from `experiment\eqpa_fig2\v2_sharing\{gpt2,gemma-2-2b}`. `src/`, `qpa_src/` and `run.py` are **byte-identical** to v2;
the LR schedule is v2's linear one (no warm-up), and every other setting is the same. Only these were changed:
- `sweep.tsv`: s ∈ {0, 0.25, 0.75, 1} × 6 values of n_mlp = 24 rows. **s = 0.5 is not re-run**; the results from `experiment\eqpa_fig2\v2_sharing\<model>\results\` are used directly (same code, same settings, same seed).
- `job_pack.sbatch`: multi-GPU packing (GPT-2: 1 job × 4 GPUs × 6 runs/GPU; Gemma: 2 jobs × 4 GPUs × 3 runs/GPU).
- `tools/plot_sharing_sweep.py` (at this level): plots on the PC after downloading.

Meaning of s: s = 1 is Ian's default, where every channel is even and z_i = z_ī (exact mirror tie); s = 0 makes every channel odd; s = 0.5 is what our v2 uses.

## Nano4 steps

1. Upload (Windows cmd on the PC):
```
cd /d "<repo>\experiment\eqpa_test"
scp -P 2222 -r sharing_sweep <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/
```
2. Nano4:
```
cd ~/work/eqpa_test/sharing_sweep/gpt2 && bash setup.sh
sbatch job_pack.sbatch 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
cd ~/work/eqpa_test/sharing_sweep/gemma-2-2b && bash setup.sh
sbatch job_pack.sbatch 0 1 2 3 4 5 6 7 8 9 10 11
sbatch job_pack.sbatch 12 13 14 15 16 17 18 19 20 21 22 23
squeue -u $USER
```
(The code is identical to the v2 that already ran, so no separate quick test; to be safe you can run `sbatch job_quick.sbatch` first.)

Check progress:
```
cd ~/work/eqpa_test/sharing_sweep/gpt2 && for f in logs/task_*.log; do echo "$f: $(grep -o 'Epoch [0-9]/[0-9].\{0,40\}' $f | tail -1)"; done
```
3. Pack the results when done (Nano4):
```
cd ~/work/eqpa_test/sharing_sweep/gpt2 && tar czf gpt2_sweep_results.tgz outputs/eqpa_v2_*/summary.json outputs/eqpa_v2_*/run_config.json outputs/eqpa_v2_*/epoch_metrics.json logs
cd ~/work/eqpa_test/sharing_sweep/gemma-2-2b && tar czf gemma-2-2b_sweep_results.tgz outputs/eqpa_v2_*/summary.json outputs/eqpa_v2_*/run_config.json outputs/eqpa_v2_*/epoch_metrics.json logs
```
4. Download (Windows cmd on the PC):
```
cd /d "<repo>\experiment\eqpa_test\sharing_sweep"
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/sharing_sweep/gpt2/gpt2_sweep_results.tgz gpt2\
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/sharing_sweep/gemma-2-2b/gemma-2-2b_sweep_results.tgz gemma-2-2b\
```
After downloading, extract into `<model>\results\` and run `python tools/plot_sharing_sweep.py`, which writes
`figures\sharing_sweep\v2-sweep_fig2_<model>_eqpa.png/.pdf` and `v2-sweep_fig2_<model>_results.csv`
(left: PPL vs number of parameters, one line per s plus a dashed v1 dense line; right: PPL vs s, one line per n_mlp).

## Expected run time
v2 with s = 0.5: GPT-2 takes about 6 hours for 6 runs per GPU; Gemma about 8–12 hours for 3 runs per GPU. The per-GPU load is the same here, so GPT-2 takes about 6 hours and Gemma about 12 hours (limits 24 h / 36 h), with all three jobs running at the same time.
`_plot_test\` holds plots made from fake data to test the plotting script; it can be ignored.

## Addition: s = 0.67 (2026-11-29)
`sweep.tsv` rows 24–29 = s = 0.67 × 6 values of n_mlp. Submit only these 6 rows and reduce the GPU count on the command line (overriding the settings in job_pack.sbatch):
```
cd ~/work/eqpa_test/sharing_sweep/gpt2 && sbatch --gres=gpu:1 --cpus-per-task=12 job_pack.sbatch 24 25 26 27 28 29
cd ~/work/eqpa_test/sharing_sweep/gemma-2-2b && sbatch --gres=gpu:2 --cpus-per-task=12 job_pack.sbatch 24 25 26 27 28 29
```
