# QPA + MLP sharing (GPT-2): Nano4 steps

Idea: keep the paper's QPA (RY + CNOT ladder, |0>ⁿ, all training settings unchanged) and replace only the mapping MLP with the even/odd sharing mapper of EQPA v2.
The only difference from EQPA v2: the QPA circuit has no X⊗ⁿ symmetry, so p_i ≠ p_ī, and therefore **every chunk feeds its own q_i into the mapper** (z_i = E(u_i) + O(v_i))
instead of computing one representative per pair. If p_i = p_ī, this is exactly v2's z_i = E+O, z_ī = E−O.

| row | method | n_mlp | s | purpose |
|---|---|---|---|---|
| 0 | qpa (original dense mapper) | 2048 | - | control on the same node |
| 1-4 | qpa_share | 2048 | 0, 0.5, 0.75, 1 | main comparison |
| 5-7 | qpa_share s 0.5/0.75 + qpa | 256 | | optional (n256 is slower) |

Test PPL is computed at the end of every epoch (`outputs/<run>/epoch_metrics.json`), so **epoch 1 already gives a preliminary result** to compare with epoch 1 of row 0.

## 1. Upload (Windows cmd on the PC)

```
cd /d "<repo>\experiment\eqpa_test"
scp -P 2222 -r qpa_sharing <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/
```

## 2. Nano4 (after logging in with ssh)

```
cd ~/work/eqpa_test/qpa_sharing/gpt2
bash setup.sh
sbatch job_pack.sbatch 0 1 2 3 4
```

1 job, 5 GPUs, one run per GPU. The job starts with a 2–3 minute check (20 real updates for every row) and stops entirely if it fails.
If the queue is stuck on QOSGrpGRES (the cluster's 64-GPU limit is full), switch to 1 GPU (all 5 runs on one GPU, slower):
`scancel <jobid>` then `sbatch --gres=gpu:1 job_pack.sbatch 0 1 2 3 4`

## 3. Progress and results (can be run at any time)

```
squeue -u $USER
sed -n '/CHECK REPORT/,$p' logs/check_*.log
for f in logs/task_*.log; do echo "$f: $(grep -o 'Epoch [0-9]/3.\{0,60\}' $f | tail -1)"; done
python3 tools/summarize.py
```

`summarize.py` prints the test PPL of every run at every epoch.

## 4. Download (after everything is done)

Nano4:
```
cd ~/work/eqpa_test/qpa_sharing/gpt2
python3 tools/summarize.py --csv results/qpa_sharing_gpt2.csv
tar czf qpa_sharing_gpt2_results.tgz outputs/qpa*/summary.json outputs/qpa*/run_config.json outputs/qpa*/epoch_metrics.json outputs/check/check_report.json results logs
```
PC:
```
cd /d "<repo>\experiment\eqpa_test\qpa_sharing\gpt2\results"
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/qpa_sharing/gpt2/qpa_sharing_gpt2_results.tgz .
```
