# eqpa_test / sharing_sweep：EQPA v2 的 sharing ratio sweep（linear LR）

複製自 `experiment\eqpa_fig2\v2_sharing\{gpt2,gemma-2-2b}`。`src/`、`qpa_src/`、`run.py` 和 v2 **byte-identical**，
LR schedule 就是 v2 的 linear（無 warm-up），其他設定也全部相同。只改了：
- `sweep.tsv`：s ∈ {0, 0.25, 0.75, 1} × 6 個 n_mlp = 24 rows。**s = 0.5 不重跑**，直接用 `experiment\eqpa_fig2\v2_sharing\<model>\results\` 的結果（同一份 code、同設定、同 seed）。
- `job_pack.sbatch`：多 GPU pack（GPT-2 1 個 job × 4 GPU × 6 runs/GPU；Gemma 2 個 job × 4 GPU × 3 runs/GPU）。
- `tools/plot_sharing_sweep.py`（在這一層）：下載後在 PC 上畫圖。

s 的意義（見 `notes\research\MLP_sharing_explained.md`）：s = 1 是 Ian 的預設，所有 channel 都是 even，z_i = z_ī（精確 mirror tie）；s = 0 全部 odd；s = 0.5 是我們 v2 用的。

## Nano4 步驟

1. 上傳（PC 的 Windows cmd）：
```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_test"
scp -P 2222 -r sharing_sweep <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/
```
2. Nano4：
```
cd ~/work/eqpa_test/sharing_sweep/gpt2 && bash setup.sh
sbatch job_pack.sbatch 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23
cd ~/work/eqpa_test/sharing_sweep/gemma-2-2b && bash setup.sh
sbatch job_pack.sbatch 0 1 2 3 4 5 6 7 8 9 10 11
sbatch job_pack.sbatch 12 13 14 15 16 17 18 19 20 21 22 23
squeue -u $USER
```
（code 和已跑過的 v2 完全相同，所以不另跑 quick test；想保險的話可以先 `sbatch job_quick.sbatch`。）

查進度：
```
cd ~/work/eqpa_test/sharing_sweep/gpt2 && for f in logs/task_*.log; do echo "$f: $(grep -o 'Epoch [0-9]/[0-9].\{0,40\}' $f | tail -1)"; done
```
3. 跑完後打包（Nano4）：
```
cd ~/work/eqpa_test/sharing_sweep/gpt2 && tar czf gpt2_sweep_results.tgz outputs/eqpa_v2_*/summary.json outputs/eqpa_v2_*/run_config.json outputs/eqpa_v2_*/epoch_metrics.json logs
cd ~/work/eqpa_test/sharing_sweep/gemma-2-2b && tar czf gemma-2-2b_sweep_results.tgz outputs/eqpa_v2_*/summary.json outputs/eqpa_v2_*/run_config.json outputs/eqpa_v2_*/epoch_metrics.json logs
```
4. 下載（PC 的 Windows cmd）：
```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_test\sharing_sweep"
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/sharing_sweep/gpt2/gpt2_sweep_results.tgz gpt2\
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/sharing_sweep/gemma-2-2b/gemma-2-2b_sweep_results.tgz gemma-2-2b\
```
下載後由 Claude 解壓縮到 `<model>\results\`，再執行 `python tools/plot_sharing_sweep.py`，輸出
`figures\sharing_sweep\v2-sweep_fig2_<model>_eqpa.png/.pdf` 與 `v2-sweep_fig2_<model>_results.csv`
（左：PPL vs 參數數，每個 s 一條線＋v1 dense 虛線；右：PPL vs s，每個 n_mlp 一條線）。

## 預估時間
v2 s = 0.5：GPT-2 每 GPU 6 runs 約 6 小時；Gemma 每 GPU 3 runs 約 8–12 小時。這次每 GPU 負載相同，所以 GPT-2 約 6 小時、Gemma 約 12 小時（上限 24 h / 36 h），三個 job 同時跑。
`_plot_test\` 是用假資料測畫圖的結果，可忽略。

## 追加：s = 0.67（2026-11-29）
`sweep.tsv` rows 24–29 = s = 0.67 × 6 個 n_mlp。只送這 6 個 row，並在命令列縮小 GPU 數（覆蓋 job_pack.sbatch 裡的設定）：
```
cd ~/work/eqpa_test/sharing_sweep/gpt2 && sbatch --gres=gpu:1 --cpus-per-task=12 job_pack.sbatch 24 25 26 27 28 29
cd ~/work/eqpa_test/sharing_sweep/gemma-2-2b && sbatch --gres=gpu:2 --cpus-per-task=12 job_pack.sbatch 24 25 26 27 28 29
```
