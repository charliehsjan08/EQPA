# EQPA v2 — Fig. 2 gemma-2-2b panel，rank r = 16（2026-12-08 改）：Nano4 步驟

2026-12-08 起這個 package 跑的是 **r = 16**（eqpa_test\rank_sweep 中 gemma-2-2b 最好的 rank），兩個 sharing：
- `sweep.tsv` rows 0–5：s = 0.75 × n_mlp 1024, 4096, 8192, 16258, 32768, 65536
- `sweep.tsv` rows 6–11：s = 0 × 同樣 6 個 n_mlp

其他設定和之前完全相同（5 epochs、dropout 0.0、LR 1e-5 linear、batch 1、seed 2025、bf16、L = 8）。
LoRA（r = 1–32）和 QPA（r = 4，論文設定）不重跑，畫圖時用 `baseline/`。
run 資料夾名稱帶 `_r16`（例如 `outputs/eqpa_v2_s0_n1024_r16`），所以 Nano4 上舊的 r = 4、s = 0.5 結果不會被覆蓋。
r = 16 時 qubit 數比 r = 4 多 2 個：n_mlp 1024 → 12 qubits … 65536 → 6 qubits。

## 1. 上傳（PC 的 Windows cmd，只傳改過的檔案）

```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_fig2\v2_sharing\gemma-2-2b"
scp -P 2222 run.py sweep.tsv job_pack.sbatch job_quick.sbatch setup.sh README_JOB.md <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_v2/gemma-2-2b/
scp -P 2222 tools/plot_fig2_v2.py <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_v2/gemma-2-2b/tools/
```

（如果 Nano4 上已經沒有 `~/work/eqpa_v2/gemma-2-2b`，改成整包上傳：先 `cd /d` 到 `...\v2_sharing`，再 `scp -P 2222 -r gemma-2-2b <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_v2/`，然後在 Nano4 跑 `bash setup.sh`。）

## 2. 在 Nano4（ssh 登入後）

```
cd ~/work/eqpa_v2/gemma-2-2b
mkdir -p logs outputs/eqpa_v2_s0.75_n8192_r16
cp ~/work/eqpa_test/rank_sweep/gemma-2-2b/outputs/eqpa_v2_s0.75_n8192_r16/*.json outputs/eqpa_v2_s0.75_n8192_r16/
Q=$(sbatch --parsable job_quick.sbatch); echo quick=$Q
sbatch --dependency=afterok:$Q job_pack.sbatch 0 1 3 4 5
sbatch --dependency=afterok:$Q job_pack.sbatch 6 7 8 9 10 11
```

- 第 2、3 行：s = 0.75、n_mlp 8192、r = 16 這個點在 rank sweep 已經跑過（同一份 code，PPL 1.4217），直接拿來用，所以第一個 pack 不跑 row 2。
  如果 `cp` 說找不到檔案，就把第一個 pack 改成 `0 1 2 3 4 5`。
- 兩個 pack 各 2 張 GPU、每張 3 個 run，account <NANO4_ACCOUNT>，上限 36 小時。之前 r = 4 每個 run 約 7–11 小時（3 個同時跑），r = 16 多 2 個 qubit，預估每包 12–20 小時；quick test 的 `projected_full_run_hours` 會給比較準的估計。
- 一共 3 個 job（quick + 2 packs），在每人 4 running / 9 queued 的限制內。

查進度：
```
squeue -u $USER
grep -A25 "QUICK TEST REPORT" logs/slurm_quick_*.log
for f in logs/task_*.log; do echo "$f: $(grep -o 'Epoch [0-9]/5.\{0,40\}' $f | tail -1)"; done
```
如果某個 pack 被 36 小時上限切掉，用同一行 sbatch 重送即可（會從最後一個完成的 epoch 接著跑，已完成的會跳過）。

## 3. 跑完後（Nano4）

```
cd ~/work/eqpa_v2/gemma-2-2b
tar czf gemma-2-2b_eqpa_v2_r16_results.tgz outputs/eqpa_v2_*_r16/summary.json outputs/eqpa_v2_*_r16/run_config.json outputs/eqpa_v2_*_r16/epoch_metrics.json logs
```

## 4. 下載（PC 的 Windows cmd）

```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_fig2\v2_sharing\gemma-2-2b"
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_v2/gemma-2-2b/gemma-2-2b_eqpa_v2_r16_results.tgz results\
```

## 5. 畫圖（PC 或 Nano4，只需要 matplotlib）

```
python tools/plot_fig2_v2.py results/outputs --out ../../../../figures/fig2_main --csv-out ../../../../results/fig2_main
```

產生兩張圖（每個 s 一張）：
- `v2-r16s0.75_fig2_gemma-2-2b_eqpa.png/.pdf` + `v2-r16s0.75_fig2_gemma-2-2b_results.csv`
- `v2-r16s0_fig2_gemma-2-2b_eqpa.png/.pdf` + `v2-r16s0_fig2_gemma-2-2b_results.csv`

只畫 r = 16 且 s 相符的 EQPA run；舊的 r = 4、s = 0.5 圖（`v2_fig2_gemma-2-2b_eqpa.*`）不會被覆蓋。
下載後告訴我，我會解壓縮、畫圖並更新 `notes\writeup\result.md`。
