# eqpa_test / rank_sweep：EQPA v2 rank sweep（linear LR）

r = 1, 2, 4, 8, 16, 32, 64；sharing s = 0.75（Charlie 2026-11-30 選）；n_mlp：GPT-2 2048、Gemma-2-2b 8192（同論文）。
code = sharing_sweep 的複本（eqpa_v2，byte-identical training code）。`sweep.tsv` 由 `make_sweep.py` 產生。
每個 model 1 個 job、7 張 GPU、每張 1 個 run；account <NANO4_ACCOUNT>。

## Nano4
上傳（PC 的 Windows cmd）：
```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_test"
scp -P 2222 -r rank_sweep <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/
```
Nano4：
```
cd ~/work/eqpa_test/rank_sweep/gpt2 && bash setup.sh && sbatch job_pack.sbatch 0 1 2 3 4 5 6
cd ~/work/eqpa_test/rank_sweep/gemma-2-2b && bash setup.sh && sbatch job_pack.sbatch 0 1 2 3 4 5 6
```
跑完打包：
```
cd ~/work/eqpa_test/rank_sweep/gpt2 && tar czf gpt2_rank_results.tgz outputs/eqpa_v2_*/summary.json outputs/eqpa_v2_*/run_config.json outputs/eqpa_v2_*/epoch_metrics.json logs
cd ~/work/eqpa_test/rank_sweep/gemma-2-2b && tar czf gemma-2-2b_rank_results.tgz outputs/eqpa_v2_*/summary.json outputs/eqpa_v2_*/run_config.json outputs/eqpa_v2_*/epoch_metrics.json logs
```
下載（PC 的 Windows cmd）：
```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_test\rank_sweep"
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/rank_sweep/gpt2/gpt2_rank_results.tgz gpt2\
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/rank_sweep/gemma-2-2b/gemma-2-2b_rank_results.tgz gemma-2-2b\
```
