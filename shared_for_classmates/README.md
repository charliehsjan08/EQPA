# EQPA / QPA / LoRA：Fig. 2 實驗資料包

這個資料夾只放 **原始資料、圖、程式**，給同學自己分析、自己寫報告用。裡面沒有分析結論或報告文字。
論文：QPA（Quantum Parameter Adaptation），arXiv:2410.09846v2，Fig. 2（test perplexity vs. trainable parameters）。

## 1. 資料夾架構

```
shared_for_classmates/
├── README.md                         ← 本檔
├── data/
│   ├── gpt2/
│   │   ├── v1_fig2_gpt2_results.csv        LoRA ×6、QPA ×6、EQPA v1 ×6 的最終結果（一列一個 run）
│   │   ├── v2_fig2_gpt2_results.csv        EQPA v2 ×6（加上同一批 LoRA ×6、QPA ×6）的最終結果
│   │   ├── runs_v1/<run>/                    每個 run 的 summary.json、run_config.json、epoch_metrics.json
│   │   ├── runs_v2/<run>/                    同上（EQPA v2）
│   │   └── logs/eqpa_v1_lora_qpa/, logs/eqpa_v2/   Nano4 上的 Slurm log 與每個 run 的 task_<row>.log
│   └── gemma-2-2b/
│       ├── v1_fig2_gemma-2-2b_results.csv  LoRA ×6、QPA ×6、EQPA v1 |+⟩ⁿ ×6、EQPA v1 |0⟩ⁿ ×6
│       ├── v2_fig2_gemma-2-2b_results.csv  EQPA v2 ×6（加上同一批 LoRA ×6、QPA ×6）的最終結果
│       ├── runs_v1/<run>/, runs_v2/<run>/
│       └── logs/eqpa_v1_lora_qpa/, logs/eqpa_v2/
├── figures/
│   ├── v1_fig2_gpt2_eqpa.png/.pdf          GPT-2：LoRA + QPA + EQPA v1（標題 without Sharing）
│   ├── v2_fig2_gpt2_eqpa.png/.pdf          GPT-2：LoRA + QPA + EQPA v2（標題 with Sharing）
│   ├── v1_fig2_gemma-2-2b_eqpa.png/.pdf    gemma-2-2b：LoRA + QPA + EQPA v1（|+⟩ⁿ 與 |0⟩ⁿ）
│   ├── v2_fig2_gemma-2-2b_eqpa.png/.pdf    gemma-2-2b：LoRA + QPA + EQPA v2
│   └── plot_scripts/make_fig2.py        從 runs_v1/、runs_v2/ 的 json 重畫上面所有圖和 CSV（只需要 matplotlib）
└── code/
    ├── env_lora39/                      基礎 conda env（python 3.9.13、torch 2.5.1+cu121、transformers 4.20.0）
    ├── eqpa_v1/gpt2/, eqpa_v1/gemma-2-2b/   LoRA / QPA / EQPA v1 的 Nano4 job package
    └── eqpa_v2/gpt2/, eqpa_v2/gemma-2-2b/   EQPA v2 的 Nano4 job package
```

（`data/gpt2/runs/` 是空資料夾，可忽略。）

## 2. Run 命名

| 名稱 | 方法 | 變動的量 |
| --- | --- | --- |
| `lora_r{1,2,4,8,16,32}` | LoRA | rank r |
| `qpa_n{...}` | QPA（作者原始 code，circuit = RY + CNOT，初始態 \|0⟩ⁿ） | chunk size n_mlp |
| `eqpa_n{...}` | EQPA v1：作者的 QPA，只把 circuit 換成 E1（初始態 \|+⟩ⁿ，L × [open-chain RZZ → 每個 qubit RX]） | n_mlp |
| `eqpa0_n{...}` | EQPA v1，E1 circuit 但初始態 \|0⟩ⁿ（只有 gemma-2-2b） | n_mlp |
| `eqpa_v2_s0.5_n{...}` | EQPA v2：E1 circuit + even/odd sharing mapper（sharing s = 0.5）取代 dense mapping MLP | n_mlp |

n_mlp：GPT-2 為 256、512、1024、2048、4096、8192；gemma-2-2b 為 1024、4096、8192、16258、32768、65536。
qubit 數由 n_mlp 決定（CSV 的 `qubits` 欄）。EQPA v2 的 sharing mapper 來自同學 Ian 的 2026-11-25 版本（概念），這裡是重新實作的版本；temperature 沒有加入。

## 3. 訓練設定

| 項目 | GPT-2 | gemma-2-2b |
| --- | --- | --- |
| Base model | `gpt2`（HF） | `google/gemma-2-2b`（HF，需同意 license） |
| Dataset | WikiText-2-raw-v1 | WikiText-2-raw-v1 |
| Adapter 位置 | 只有 `lm_head` | 只有 `lm_head` |
| Epochs | 3 | 5 |
| Learning rate | 1e-5，linear decay 到 0，**no warmup** | 同左 |
| Optimizer | AdamW（transformers legacy），eps 1e-6，weight decay 0 | 同左 |
| Batch size / seq length | 1 / 512 | 1 / 512 |
| Dropout | 0.05 | 0.0 |
| Precision | fp16 autocast（train），fp32（eval） | bf16 autocast（train），fp32（eval） |
| LoRA α | 2r | 2r |
| QPA / EQPA | rank 4，circuit depth L = 8 | rank 4，L = 8 |
| Seed | 2025 | 2025 |
| GPU | NCHC Nano4，NVIDIA H200 | 同左 |

完整設定在每個 run 的 `run_config.json`（含套件版本、parameter 數、指令列）。每個 epoch 的 train loss / test PPL 在 `summary.json` 的 `history` 與 `epoch_metrics.json`。
`train_hours`（CSV）是 wall time；多個 run 會擠在同一張 GPU 上同時跑（`job_pack.sbatch`），所以這個時間不能直接當作單一 run 的速度比較。

## 4. 已知限制

- 每個設定只跑 **1 個 seed**（2025），沒有 error bar。
- 沒有做「q 固定為常數」的 ablation。
- LR 統一用 1e-5（論文 Table 4 給 LoRA 和 QPA 的值）。QPA / EQPA 在這個 LR 下的結果和論文有小差距；較高 LR 的測試不在這個資料包。
- 論文 Fig. 2 第二個 panel 標示為 Gemma；這裡用 `google/gemma-2-2b` 跑。
- 評估時 QPA/EQPA 的 basis features 每次 forward 重新產生（沿用作者 code），見 `run_config.json` 的 `basis_features`。

## 5. 在 Nano4 上重跑

路徑依照原始 job 的位置：v1 放 `~/work/eqpa_fig2/<panel>`，v2 放 `~/work/eqpa_v2/<panel>`（v2 的 `setup.sh` 會直接連到 v1 的 `.venv` 與 `data`）。
Slurm script 裡的 `<PROJECT_ID>` 請換成自己的計畫代號；log 裡的 `<USER>` 是原本的帳號名稱，已遮掉。

1. **基礎 env**（只做一次）：把 `code/env_lora39/` 傳到 Nano4，先 `cp -r ../eqpa_v1/gpt2/data .`（tokenizer + WikiText-2；weights 會由 `get_data.sh` 下載），再 `bash setup.sh`。會建立 conda env `lora39`。
2. **EQPA v1 / LoRA / QPA**（例：GPT-2）：
   ```
   cd ~/work/eqpa_fig2/gpt2
   bash setup.sh                 # .venv = lora39 + TorchQuantum 0.1.7 + Qiskit 0.45
   sbatch job_quick.sbatch       # 快速測試，含 circuit self-test
   sbatch job_pack.sbatch 0 1 2 3 4 5    # 數字 = sweep.tsv 的 row；同一個 job 的 run 同時跑在 1 張 GPU
   ```
   gemma-2-2b：`setup.sh` 前要 `export HF_TOKEN=...`（下載 ~10 GB weights）；`job_pack.sbatch` 用 2 張 GPU，檔頭有分組範例。
   p_8gpus 每人最多 4 個 running / 9 個 queued job，所以用 `job_pack.sbatch` 把多個 run 放進同一個 job。
3. **EQPA v2**：v1 的 setup 完成後
   ```
   cd ~/work/eqpa_v2/gpt2
   bash setup.sh
   Q=$(sbatch --parsable job_quick.sbatch); sbatch --dependency=afterok:$Q job_pack.sbatch 0 1 2 3 4 5
   ```
4. 中斷的 run 重新送同樣的 row 會從最後完成的 epoch 接著跑。結果寫到 `outputs/<run>/`。
5. **畫圖**（筆電即可，只讀 json，不需要 GPU）：
   ```
   python figures/plot_scripts/make_fig2.py --out figures \
       --gpt2-v1 data/gpt2/runs_v1 --gpt2-v2 data/gpt2/runs_v2 \
       --gemma22b-v1 data/gemma-2-2b/runs_v1 --gemma22b-v2 data/gemma-2-2b/runs_v2
   ```
   會寫出 `<version>_fig2_<model>_eqpa.png/.pdf` 和 `<version>_fig2_<model>_results.csv`。v2 的圖沿用同一個 model 的 v1 資料夾裡的 LoRA / QPA run。產生的 CSV 和 `data/*/*.csv` 相同（已檢查）。

### 程式檔案

| 檔案 | 內容 |
| --- | --- |
| `qpa_src/qpa_lora.py` | 作者原始檔，和 GitHub `CYLphysics/QPA` @ f98604f 相同 |
| `qpa_src/eqpa_lora.py` | 同一個檔案，只改 `class QLayer`（E1 circuit） |
| `qpa_src/eqpa_zero_lora.py` | 同上，初始態 \|0⟩ⁿ（gemma-2-2b 的 `eqpa0`） |
| `qpa_src/eqpa_v2_lora.py` | `eqpa_lora.py` + sharing mapper（取代 `QT_HyperNet` 的 MLP） |
| `src/train.py` | 訓練 / 評估 script |
| `run.py` | 入口：`--quick`、`--task N`（`sweep.tsv` 的 row）或 `--method/--rank/--chunk` |
| `sweep.tsv` | 每個 row 對應一個 run |
| `tools/check_circuits.py`, `tools/check_v2.py` | circuit / parameter 數 / gradient 自我測試（quick test 會跑） |
| `setup.sh`, `constraints.txt`, `torchquantum-0.1.7.tar.gz` | 環境建立 |
| `job_quick.sbatch`, `job_pack.sbatch`, `job_sweep.sbatch` | Slurm script |
| `data/` | WikiText-2 與 GPT-2 tokenizer（不含 model weights） |

## 6. 各 run 耗時（Nano4，H200）

數字來自每個 run 的 `summary.json`：`total_training_seconds`（train）與 `total_evaluation_seconds`（每個 epoch 結束後的 test set eval，fp32）。全部 run 都是一次跑完，沒有中斷後 resume。
median s/update 是每個 epoch 的 `median_seconds_per_update` 再取中位數（batch 1，所以 1 update = 1 個 sequence）。

注意：這些是 **多個 run 擠在同一張 GPU 上同時跑** 的 wall time，不是單獨佔一張 GPU 的速度。而且 LoRA 較早跑完，之後同一張 GPU 上的負載會改變，所以不同方法之間的耗時不能直接當成速度比較。參考：GPT-2 LoRA r4 單獨佔一張 H200 時（2026-11-16 的重現 job）是 17 分 38 秒，同時跑 6 個時是 0:40。

**GPT-2，LoRA / QPA / EQPA v1**：3 個 Slurm job，每個 job 1 張 H200 同時跑 6 個 run（LoRA ×2、QPA ×2、EQPA ×2）。2026-11-18。

| run | epochs | train (h:mm) | eval (h:mm) | train + eval (h:mm) | median s/update |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lora_r1` | 3 | 0:35 | 0:04 | 0:39 | 0.019 |
| `lora_r2` | 3 | 0:36 | 0:04 | 0:39 | 0.019 |
| `lora_r4` | 3 | 0:37 | 0:04 | 0:40 | 0.020 |
| `lora_r8` | 3 | 0:35 | 0:04 | 0:39 | 0.019 |
| `lora_r16` | 3 | 0:36 | 0:04 | 0:39 | 0.019 |
| `lora_r32` | 3 | 0:37 | 0:04 | 0:41 | 0.020 |
| `qpa_n256` | 3 | 3:56 | 0:09 | 4:05 | 0.124 |
| `qpa_n512` | 3 | 3:41 | 0:09 | 3:49 | 0.115 |
| `qpa_n1024` | 3 | 3:17 | 0:07 | 3:24 | 0.104 |
| `qpa_n2048` | 3 | 3:08 | 0:08 | 3:16 | 0.090 |
| `qpa_n4096` | 3 | 2:48 | 0:07 | 2:55 | 0.080 |
| `qpa_n8192` | 3 | 2:25 | 0:06 | 2:31 | 0.068 |
| `eqpa_n256` | 3 | 4:50 | 0:09 | 4:59 | 0.163 |
| `eqpa_n512` | 3 | 4:27 | 0:08 | 4:35 | 0.150 |
| `eqpa_n1024` | 3 | 4:05 | 0:07 | 4:12 | 0.133 |
| `eqpa_n2048` | 3 | 3:47 | 0:08 | 3:56 | 0.114 |
| `eqpa_n4096` | 3 | 3:25 | 0:07 | 3:32 | 0.104 |
| `eqpa_n8192` | 3 | 2:54 | 0:07 | 3:01 | 0.085 |

**gemma-2-2b，LoRA / QPA / EQPA v1（|+⟩ⁿ、|0⟩ⁿ）**：4 個 Slurm job，每個 job 2 張 H200、6 個 run，每張 GPU 同時 3 個 run。2026-11-20。

| run | epochs | train (h:mm) | eval (h:mm) | train + eval (h:mm) | median s/update |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lora_r1` | 5 | 3:43 | 1:01 | 4:44 | 0.067 |
| `lora_r2` | 5 | 3:45 | 1:01 | 4:45 | 0.067 |
| `lora_r4` | 5 | 2:45 | 0:44 | 3:29 | 0.051 |
| `lora_r8` | 5 | 3:52 | 1:03 | 4:55 | 0.073 |
| `lora_r16` | 5 | 3:52 | 1:02 | 4:55 | 0.073 |
| `lora_r32` | 5 | 3:03 | 0:49 | 3:53 | 0.058 |
| `qpa_n1024` | 5 | 8:48 | 0:54 | 9:42 | 0.166 |
| `qpa_n4096` | 5 | 8:05 | 0:56 | 9:01 | 0.159 |
| `qpa_n8192` | 5 | 7:57 | 1:04 | 9:00 | 0.155 |
| `qpa_n16258` | 5 | 7:18 | 1:06 | 8:24 | 0.139 |
| `qpa_n32768` | 5 | 7:09 | 1:06 | 8:14 | 0.138 |
| `qpa_n65536` | 5 | 6:41 | 1:09 | 7:50 | 0.129 |
| `eqpa_n1024` | 5 | 10:18 | 0:34 | 10:53 | 0.135 |
| `eqpa_n4096` | 5 | 8:52 | 0:51 | 9:42 | 0.136 |
| `eqpa_n8192` | 5 | 8:35 | 0:51 | 9:26 | 0.136 |
| `eqpa_n16258` | 5 | 8:03 | 0:45 | 8:48 | 0.096 |
| `eqpa_n32768` | 5 | 7:16 | 0:51 | 8:07 | 0.104 |
| `eqpa_n65536` | 5 | 6:56 | 0:49 | 7:45 | 0.104 |
| `eqpa0_n1024` | 5 | 10:10 | 0:54 | 11:04 | 0.208 |
| `eqpa0_n4096` | 5 | 9:17 | 0:54 | 10:10 | 0.177 |
| `eqpa0_n8192` | 5 | 8:03 | 1:02 | 9:05 | 0.156 |
| `eqpa0_n16258` | 5 | 7:43 | 0:55 | 8:38 | 0.139 |
| `eqpa0_n32768` | 5 | 7:16 | 0:55 | 8:11 | 0.131 |
| `eqpa0_n65536` | 5 | 6:42 | 1:09 | 7:51 | 0.129 |

**GPT-2，EQPA v2**：1 個 Slurm job，1 張 H200 同時跑 6 個 run。2026-11-26。

| run | epochs | train (h:mm) | eval (h:mm) | train + eval (h:mm) | median s/update |
| --- | ---: | ---: | ---: | ---: | ---: |
| `eqpa_v2_s0.5_n256` | 3 | 6:02 | 0:13 | 6:15 | 0.227 |
| `eqpa_v2_s0.5_n512` | 3 | 5:46 | 0:13 | 5:59 | 0.212 |
| `eqpa_v2_s0.5_n1024` | 3 | 5:21 | 0:12 | 5:34 | 0.191 |
| `eqpa_v2_s0.5_n2048` | 3 | 4:55 | 0:13 | 5:08 | 0.170 |
| `eqpa_v2_s0.5_n4096` | 3 | 4:21 | 0:12 | 4:33 | 0.146 |
| `eqpa_v2_s0.5_n8192` | 3 | 3:41 | 0:10 | 3:52 | 0.120 |

**gemma-2-2b，EQPA v2**：1 個 Slurm job，2 張 H200、6 個 run，每張 GPU 同時 3 個 run。2026-11-26 ～ 27。

| run | epochs | train (h:mm) | eval (h:mm) | train + eval (h:mm) | median s/update |
| --- | ---: | ---: | ---: | ---: | ---: |
| `eqpa_v2_s0.5_n1024` | 5 | 10:54 | 0:56 | 11:49 | 0.237 |
| `eqpa_v2_s0.5_n4096` | 5 | 9:20 | 0:54 | 10:14 | 0.195 |
| `eqpa_v2_s0.5_n8192` | 5 | 8:37 | 0:55 | 9:32 | 0.167 |
| `eqpa_v2_s0.5_n16258` | 5 | 8:27 | 0:51 | 9:18 | 0.172 |
| `eqpa_v2_s0.5_n32768` | 5 | 7:27 | 0:54 | 8:21 | 0.142 |
| `eqpa_v2_s0.5_n65536` | 5 | 6:40 | 0:51 | 7:31 | 0.129 |
