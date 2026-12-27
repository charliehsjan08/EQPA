# EQPA v2 — Fig. 2 gpt2 panel：Nano4 步驟

只跑 EQPA v2（sharing 0.5）的 6 個 n_mlp，見 `sweep.tsv`。LoRA 和 QPA 不重跑，畫圖時用 `baseline/`。
設定和 `../../eqpa_fig2/gpt2` 完全相同（3 epochs）。

## 1. 上傳（在 PC 的 Windows cmd，第一次兩個 panel 一起傳）

```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_fig2\v2_sharing"
scp -P 2222 -r gpt2 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_v2/
```

## 2. 在 Nano4（ssh 登入後）

```
cd ~/work/eqpa_v2/gpt2
bash setup.sh
Q=$(sbatch --parsable job_quick.sbatch); echo quick=$Q
sbatch --dependency=afterok:$Q job_pack.sbatch 0 1 2 3 4 5
```

`setup.sh` 只建立兩個 symlink：`.venv` 和 `data` 指到 `~/work/eqpa_fig2/gpt2`（v1 的環境和資料），不下載任何東西。
如果它說找不到 `~/work/eqpa_fig2/gpt2`，先告訴我。

資源：quick test 1 張 GPU；正式跑 1 個 job、1 張 GPU（6 個 run 同時跑）。v1 的 EQPA 每個 run 約 3 到 5 小時（6 個同時跑），所以整包約 5 小時，上限設 24 小時。

查進度：
```
squeue -u $USER
grep -A25 "QUICK TEST REPORT" logs/slurm_quick_*.log
for f in logs/task_*.log; do echo "$f: $(grep -o 'Epoch [0-9]/3.\{0,40\}' $f | tail -1)"; done
```

## 3. 跑完後（Nano4）

```
cd ~/work/eqpa_v2/gpt2
source .venv/bin/activate
python tools/plot_fig2_v2.py
tar czf gpt2_eqpa_v2_results.tgz outputs/eqpa_v2_*/summary.json outputs/eqpa_v2_*/run_config.json outputs/eqpa_v2_*/epoch_metrics.json outputs/fig2_gpt2_* logs
```

## 4. 下載（PC 的 Windows cmd）

```
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_v2/gpt2/gpt2_eqpa_v2_results.tgz "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_fig2\v2_sharing\gpt2\results"
```

下載後告訴我，我會解壓縮，把 `fig2_gpt2_eqpa_v2.png/.pdf` 和 `fig2_gpt2_results_v2.csv` 歸到 `figures\fig2_main\（CSV：results\fig2_main\）`，並更新 `notes\writeup\result.md`。
