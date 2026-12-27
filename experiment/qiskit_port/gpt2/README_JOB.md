# Qiskit port — 主結果 (Fig. 2, GPT-2) 的 Qiskit 版本：Nano4 步驟

## 這包做了什麼

課程要求 quantum circuit 要用 **Qiskit** 實作，並在 simulator 或 QPU 上執行。原本的 training code 用 TorchQuantum。
這包把 **circuit 部分換成 Qiskit**，其他 classical 部分（GPT-2、LoRA、mapper、sharing、learning rate、seed…）全部不變。

| 檔案 | 內容 |
|---|---|
| `qpa_src/qiskit_circuits.py` | 新的。用 `QuantumCircuit` + `ParameterVector` 建 circuit，在 **Qiskit Aer** (`AerSimulator`, statevector, double) 上執行，輸出 2^n 個 probability。Gradient 用 **parameter-shift rule**（也在 Aer 上跑 2K 個 shifted circuit）。 |
| `qpa_src/eqpa_v2_qiskit_lora.py` | = `eqpa_v2_lora.py`，只把 `QLayer` 換成 Qiskit E1 circuit（\|+⟩ⁿ, L × [RZZ chain → RX]）。 |
| `qpa_src/qpa_qiskit_lora.py` | = 作者的 `qpa_lora.py`，只把 `QLayer` 換成 Qiskit RY+CNOT circuit（\|0⟩ⁿ）。 |
| `reference_tq/` | 原本 TorchQuantum 版本，只給 `tools/check_qiskit.py` 對照用。 |
| `tools/check_qiskit.py` | Qiskit vs TorchQuantum：初始 angle、probability、gradient、整個 generator。 |
| `tools/compare_tq.py` | 跑完（或跑到一半）後，把 Qiskit 的 test PPL 和之前 TorchQuantum 的同一 epoch 比較。 |
| `tools/draw_qiskit_circuits.py` | 用 Qiskit 自己的 drawer 畫 circuit（`figures/`）。 |

已經在 cloud 上用**和 Nano4 相同版本**（qiskit 0.45.0, qiskit-aer 0.13.0, torch 2.5.1, torchquantum 0.1.7）檢查過：
QPA 和 EQPA、n = 5…10 全部 OK。同 seed 初始 angle 完全相同，max|Δp| ≤ 8e-8，gradient 相對差 ≤ 2e-6
（差異來自 TorchQuantum 用 complex64）。完整的 EQPA v2 generator 輸出相對差 2e-7。log 在 `results/local_check/`。

`sweep.tsv`（同 seed、同設定，所以理論上應該重現之前的 PPL，差異只來自 float 誤差）：

| row | method | n_mlp | qubits | 之前 TorchQuantum 3-epoch PPL |
|---|---|---|---|---|
| 0 | EQPA v2 s=0.5 | 2048 | 7 | 1.57874 |
| 1 | QPA | 2048 | 7 | 1.58506 |
| 2 | EQPA v2 s=0.5 | 256 | 10 | 1.59452 |
| 3 | QPA | 256 | 10 | 1.62393 |

## 1. 上傳（PC 的 Windows cmd）

```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment"
scp -P 2222 -r qiskit_port <NANO4_USER>@nano4.nchc.org.tw:~/work/
```

## 2. 在 Nano4（ssh 登入後）

```
cd ~/work/qiskit_port/gpt2
bash setup.sh
Q=$(sbatch --parsable job_quick.sbatch); echo quick=$Q
sbatch --dependency=afterok:$Q job_pack.sbatch 0 2
sbatch --dependency=afterok:$Q job_pack.sbatch 1 3
```

`setup.sh` 只建立 `.venv` 和 `data` 兩個 symlink 指到 `~/work/eqpa_fig2/gpt2`（v1 的環境已經有 Qiskit 0.45 + Aer 0.13），不下載任何東西。
如果 sbatch 說 wallet 0 credits，加 `--account=<NANO4_ACCOUNT>` 再送一次。

Quick test（約 15–30 分鐘）先跑 `check_qiskit.py`、`check_v2.py`、4 個 smoke run、resume 測試，最後印 `QUICK TEST REPORT`（含每個 run 預估幾小時）。
正式 run 分兩個 job（每個 1 張 GPU、12 CPU 是 Nano4 的上限、2 個 run）：`sbatch job_pack.sbatch 0 2` 和 `sbatch job_pack.sbatch 1 3`。

查進度：
```
squeue -u $USER
grep "check_qiskit\|-> OK\|-> FAIL" logs/slurm_quick_*.log | tail -20
grep -A30 "QUICK TEST REPORT" logs/slurm_quick_*.log
for f in logs/task_*.log; do echo "$f: $(grep -o 'Epoch [0-9]/3.\{0,40\}' $f | tail -1)"; done
python3 tools/compare_tq.py
```

## 3. 跑完後（Nano4）

```
cd ~/work/qiskit_port/gpt2
python3 tools/compare_tq.py
tar czf qiskit_port_results.tgz outputs/check_qiskit.json outputs/qiskit_vs_torchquantum.csv outputs/qiskit_*/summary.json outputs/qiskit_*/run_config.json outputs/qiskit_*/epoch_metrics.json outputs/quick/quick_report.json logs
```

## 4. 下載（PC 的 Windows cmd）

```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\qiskit_port\gpt2"
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/qiskit_port/gpt2/qiskit_port_results.tgz results\
```
