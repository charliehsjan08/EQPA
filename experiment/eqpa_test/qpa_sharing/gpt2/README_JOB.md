# QPA + MLP sharing (GPT-2)：Nano4 步驟

想法：論文的 QPA（RY + CNOT ladder、|0>ⁿ、所有訓練設定都不變），只把 mapping MLP 換成 EQPA v2 的 even/odd sharing mapper。
和 EQPA v2 唯一的差別：QPA 的 circuit 沒有 X⊗ⁿ symmetry，p_i ≠ p_ī，所以**每個 chunk 都用自己的 q_i 進 mapper**（z_i = E(u_i) + O(v_i)），
不做「一對只算一個 representative」。若 p_i = p_ī，這就和 v2 的 z_i = E+O、z_ī = E−O 完全一樣。

| row | method | n_mlp | s | 用途 |
|---|---|---|---|---|
| 0 | qpa（原版 dense mapper） | 2048 | - | 同一個 node 上的對照組 |
| 1-4 | qpa_share | 2048 | 0, 0.5, 0.75, 1 | 主要比較 |
| 5-7 | qpa_share s 0.5/0.75 + qpa | 256 | | 選做（n256 比較慢） |

每個 epoch 結束都會算 test PPL（`outputs/<run>/epoch_metrics.json`），所以 **epoch 1 就是初步結果**，和 row 0 的 epoch 1 比。

## 1. 上傳（PC 的 Windows cmd）

```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_test"
scp -P 2222 -r qpa_sharing <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/
```

## 2. Nano4（ssh 登入後）

```
cd ~/work/eqpa_test/qpa_sharing/gpt2
bash setup.sh
sbatch job_pack.sbatch 0 1 2 3 4
```

1 個 job、5 張 GPU、每張 GPU 跑 1 個 run。job 一開始先跑 2-3 分鐘的 check（每個 row 都做 20 個 real update），失敗就整個停下。
如果 queue 卡在 QOSGrpGRES（cluster 的 64 GPU 上限滿了），改成 1 張 GPU（5 個 run 擠一張，比較慢）：
`scancel <jobid>` 然後 `sbatch --gres=gpu:1 job_pack.sbatch 0 1 2 3 4`

## 3. 看進度和結果（隨時可以跑）

```
squeue -u $USER
sed -n '/CHECK REPORT/,$p' logs/check_*.log
for f in logs/task_*.log; do echo "$f: $(grep -o 'Epoch [0-9]/3.\{0,60\}' $f | tail -1)"; done
python3 tools/summarize.py
```

`summarize.py` 印出每個 run 每個 epoch 的 test PPL，把整段輸出貼給我就好。

## 4. 下載（全部跑完後）

Nano4：
```
cd ~/work/eqpa_test/qpa_sharing/gpt2
python3 tools/summarize.py --csv results/qpa_sharing_gpt2.csv
tar czf qpa_sharing_gpt2_results.tgz outputs/qpa*/summary.json outputs/qpa*/run_config.json outputs/qpa*/epoch_metrics.json outputs/check/check_report.json results logs
```
PC：
```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_test\qpa_sharing\gpt2\results"
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/qpa_sharing/gpt2/qpa_sharing_gpt2_results.tgz .
```
