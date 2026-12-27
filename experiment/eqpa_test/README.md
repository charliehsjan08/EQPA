# eqpa_test：v1（without Sharing）+ warm-up + cosine LR schedule

複製自 `experiment\eqpa_fig2\v1\gpt2` 與 `experiment\eqpa_fig2\v1\gemma-2-2b`（v1，EQPA without Sharing），
**只改 LR schedule**：原本是 linear decay、0 warm-up；這裡改成 linear warm-up（總 update 數的 3% 或 10%）再 cosine decay 到 0。
其他設定（LR peak 1e-5、epochs、dropout、batch、seed、circuit、MLP）全部和 v1 一樣。

## LR schedule 的來源（Ian 的 code）

`classmate_ian\20261123-Ian\experiments.py` 和 `20261125-Ian\experiments.py` 都有：
`--lr-schedule {linear,cosine}`（預設 linear）、`--warmup-ratio`（預設 CPT 0.03、IFT 0.10），
`COSINE_WARMUP_RATIOS = {'cpt': 0.03, 'ift': 0.10}`。公式（20261125 版 Block 11）：
warm-up steps = max(1, round(ratio × total_steps))，前段 LR 線性升到 peak，之後 0.5·(1+cos(π·progress)) 降到 0。
`src/train.py` 裡的 cosine 分支逐行照抄這個公式（標註 `eqpa_test edit`）。

## 改了什麼

| 檔案 | 改動 |
|---|---|
| `src/train.py` | 新增 `--lr-schedule`、`--warmup-ratio`；cosine 分支 = Ian 的公式；`lr_schedule`、`warmup_ratio` 寫進 run_config 與 resume signature，`lr_warmup_steps` 記錄實際 warm-up 步數。預設仍是 linear（不給參數時行為和 v1 相同）。 |
| `run.py` | 每個 run 都加 `--lr-schedule cosine --warmup-ratio 0.03/0.10`；輸出到 `outputs/w3/` 或 `outputs/w10/`；GPT-2 版多了 `--gpu`（多 GPU pack 用）。 |
| `sweep.tsv` | 多一欄 `warmup`：rows 0–17 = 3%，rows 18–35 = 10%（各 18 runs：LoRA r1–32、QPA、EQPA）。gemma 不含 optional 的 EQPA \|0⟩ⁿ。 |
| `job_pack.sbatch` | 一個 job = 一張圖（一個 warm-up 的 18 runs）。GPT-2 用 3 GPU（每 GPU 6 runs），Gemma 用 6 GPU（每 GPU 3 runs）。 |
| `setup.sh`、`job_*.sbatch` | 重用 v1 的 env：`PATH=~/work/eqpa_fig2/<model>/.venv/bin` + `PYTHONPATH=.../torchquantum`，不 `source activate`；`data` symlink 到 v1。 |
| `tools/plot_fig2_cosine.py` | 畫兩張圖：`v1-cos3_fig2_<model>_eqpa.png/.pdf`、`v1-cos10_...`，CSV `v1-cos3_fig2_<model>_results.csv`。標題 `GPT-2, Wikitext-2, without Sharing, 3%` 等。 |
| `_unused_from_v1/` | v1 用不到的檔案（沒有刪除權限，所以搬到這裡）。 |

LoRA、QPA 也用新的 schedule 重跑，這樣同一張圖裡三條曲線的 schedule 一致。

## Nano4 步驟

1. 上傳（PC 的 Windows cmd）：
```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment"
scp -P 2222 -r eqpa_test <NANO4_USER>@nano4.nchc.org.tw:~/work/
```
2. Nano4（`ssh -p 22 <NANO4_USER>@nano4.nchc.org.tw`）：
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
共 6 個 job（≤ 9 queued），quick 跑完後 4 個 pack 同時跑（= 4 running 上限），共 3+3+6+6 = 18 張 GPU。

查進度：
```
grep -A25 "QUICK TEST REPORT" ~/work/eqpa_test/*/logs/slurm_quick_*.log
cd ~/work/eqpa_test/gpt2 && for f in logs/task_*.log; do echo "$f: $(grep -o 'Epoch [0-9]/[0-9].\{0,40\}' $f | tail -1)"; done
```
3. 全部跑完後（Nano4，每個 model 資料夾各做一次）：
```
cd ~/work/eqpa_test/gpt2
export PATH=$HOME/work/eqpa_fig2/gpt2/.venv/bin:$PATH
python tools/plot_fig2_cosine.py
tar czf gpt2_cos_results.tgz outputs/w*/*/summary.json outputs/w*/*/run_config.json outputs/w*/*/epoch_metrics.json outputs/v1-cos* logs
```
（gemma：把 `gpt2` 換成 `gemma-2-2b`，tgz 叫 `gemma-2-2b_cos_results.tgz`。）
4. 下載（PC 的 Windows cmd）：
```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_test"
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/gpt2/gpt2_cos_results.tgz gpt2\
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/gemma-2-2b/gemma-2-2b_cos_results.tgz gemma-2-2b\
```

## 預估時間
GPT-2 每 GPU 6 runs，和 v1 一樣約 12 小時；Gemma 每 GPU 3 runs，和 v1 一樣約 10–16 小時（上限 36 h）。
四個 pack 同時跑的話，整批約 半天到 一天，取決於排隊（8gpus 全 cluster 只允許 64 GPU 同時使用）。
