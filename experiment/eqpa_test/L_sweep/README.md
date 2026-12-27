# eqpa_test / L_sweep：EQPA v2 circuit depth L sweep（linear LR）

L ∈ {16, 32, 64, 128, 256}（rows 0-4）與 2026-12-01 新增的 L ∈ {1, 2, 4}（rows 5-7）；L = 8 沿用 ../rank_sweep。GPT-2：r = 4、s = 0.75、n_mlp = 2048；Gemma-2-2b：r = 16、s = 0.75、n_mlp = 8192。
code = rank_sweep 的複本，只有 run.py 多讀 sweep.tsv 第 6 欄（depth）。`sweep.tsv` 由 `make_sweep.py` 產生。
每個 model 1 個 job、5 張 GPU、每張 1 個 run；account <NANO4_ACCOUNT>；上限 36 h（中斷後重送同一行會從最後的 epoch 接著跑）。

## Nano4
上傳（PC 的 Windows cmd）：
```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_test"
scp -P 2222 -r L_sweep <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/
```
Nano4：
```
cd ~/work/eqpa_test/L_sweep/gpt2 && bash setup.sh && sbatch job_pack.sbatch 0 1 2 3 4
cd ~/work/eqpa_test/L_sweep/gemma-2-2b && bash setup.sh && sbatch job_pack.sbatch 0 1 2 3 4
```
新增的 L = 1, 2, 4（3 張 GPU、12 h）：
```
cd ~/work/eqpa_test/L_sweep/gpt2 && sbatch --gres=gpu:3 --cpus-per-task=12 --time=12:00:00 job_pack.sbatch 5 6 7
cd ~/work/eqpa_test/L_sweep/gemma-2-2b && sbatch --gres=gpu:3 --cpus-per-task=12 --time=12:00:00 job_pack.sbatch 5 6 7
```
速度檢查（開始後約 15 分鐘）：
```
cd ~/work/eqpa_test/L_sweep && for m in gpt2 gemma-2-2b; do for f in $m/logs/task_*.log; do echo "$f: $(grep -E 'update [0-9]+/|Error|Traceback' $f | tail -1)"; done; done
```
跑完打包（Nano4）與下載（PC）：
```
cd ~/work/eqpa_test/L_sweep/gpt2 && tar czf gpt2_L_results.tgz outputs/eqpa_v2_*/summary.json outputs/eqpa_v2_*/run_config.json outputs/eqpa_v2_*/epoch_metrics.json logs
cd ~/work/eqpa_test/L_sweep/gemma-2-2b && tar czf gemma-2-2b_L_results.tgz outputs/eqpa_v2_*/summary.json outputs/eqpa_v2_*/run_config.json outputs/eqpa_v2_*/epoch_metrics.json logs
```
```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_test\L_sweep"
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/L_sweep/gpt2/gpt2_L_results.tgz gpt2\
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/L_sweep/gemma-2-2b/gemma-2-2b_L_results.tgz gemma-2-2b\
```
畫圖（PC）：`python tools/plot_L_sweep.py` → `figures\L_sweep\v2-L_fig2_<model>_eqpa.png/.pdf`。
