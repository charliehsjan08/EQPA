# EQPA v2：E1 circuit + MLP sharing（Fig. 2，GPT-2 與 gemma-2-2b）

## 2026-12-08：gemma-2-2b 改成 r = 16

`gemma-2-2b/` 現在跑 EQPA v2 **r = 16**（rank sweep 最佳），s = 0.75 與 s = 0 各 6 個 n_mlp（`sweep.tsv` 12 rows），畫成兩張圖 `v2-r16s0.75_…`、`v2-r16s0_…`。步驟見 `gemma-2-2b/README_JOB.md`。下面的表格是原本 r = 4、s = 0.5 版本的說明（結果仍在 `gemma-2-2b/results/`）。

EQPA v2 = 我們的 EQPA（作者的 QPA，circuit 換成 E1：|+⟩ⁿ，L × [open-chain RZZ → RX]）
再把 dense mapping MLP 換成同學（Ian，2026-11-25 版）的 **even/odd sharing mapper**。
**Temperature 沒有搬進來。** 原本的 EQPA（`../eqpa_fig2/`）一個字都沒改。

原理與所有細節：`notes\research\MLP_sharing_explained.md`。

```
eqpa_v2/
├── README.md                ← 本檔
├── gpt2/                    Fig. 2 GPT-2 panel：EQPA v2 × 6 個 n_mlp（256 … 8192）
└── gemma-2-2b/              Fig. 2 Gemma panel：EQPA v2 × 6 個 n_mlp（1024 … 65536）
    ├── README_JOB.md        Nano4 步驟（可直接貼上的指令）
    ├── qpa_src/eqpa_v2_lora.py   eqpa_lora.py 的複本，只換掉 QT_HyperNet（見檔內註解）
    ├── src/train.py         v1 的 train.py + 2 處標記 "EQPA v2 edit"
    ├── run.py  sweep.tsv  job_quick.sbatch  job_pack.sbatch  setup.sh
    ├── tools/check_v2.py    參數數、對稱關係、gradient 的自我測試（quick test 會跑）
    ├── tools/plot_fig2_v2.py  畫圖：LoRA/QPA 用 baseline/ 的舊結果，EQPA 用新的 v2 結果
    ├── baseline/            舊的 LoRA + QPA 結果（從 results\fig2_main\ 的 CSV 複製，不重跑）
    └── logs/
```

## 設計決定

| 項目 | 決定 | 原因 |
| --- | --- | --- |
| sharing ratio s | **0.5**（sweep.tsv 的 `sharing` 欄，可改） | s = 1.0（同學的預設）是精確的 mirror tie（z_i = z_ī），不能解決問題；s = 0.5 才有 E ± O。 |
| 其他設定 | 和 v1 完全相同 | GPT-2：3 epochs、dropout 0.05、fp16；gemma-2-2b：5 epochs、dropout 0.0、bf16；兩者 LR 1e-5、batch 1、seed 2025、L = 8、rank 4。 |
| Evaluation | 沿用我們的做法（每次 forward 重新產生 A/B） | sharing mapper 是 deterministic，和同學的「固定 A/B」結果完全相同；也和 baseline 一致。 |
| LoRA、QPA | 不重跑 | 畫圖時用 baseline/ 的舊結果。 |
| 圖 | 標題、legend 和舊圖一樣，**不標 v2** | 檔名帶 `_v2`：`fig2_gpt2_eqpa_v2.png/.pdf`、`fig2_gemma-2-2b_eqpa_v2.png/.pdf`、`*_results_v2.csv`。 |

## 已做的驗證（cloud container，CPU torch 2.15 + TorchQuantum 0.1.7）

- `eqpa_v2_lora.py` 和同學的 `lora_models.py`（`--sharing s`）載入相同權重後，產生的 weights **完全相同**（max 差 0.0），s = 0、0.5、1 都試過，GPT-2 與 gemma-2-2b 各兩個 n_mlp。
- 兩個 panel 全部 n_mlp × s ∈ {0, 0.5, 1} 的參數數都和預先算好的值一致；每個 trainable tensor 都有 gradient；`tools/check_v2.py` 全部 OK。
- `tools/plot_fig2_v2.py` 用假資料跑過，輸出檔名正確。
- 沒有做 GPU 訓練（照規定，訓練一律在 Nano4）。

## EQPA v2 參數數（s = 0.5）vs v1

| GPT-2 n_mlp | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EQPA v1 | 47,320 | 55,720 | 72,568 | 106,312 | 173,848 | 308,968 |
| EQPA v2 | 28,104 | 36,504 | 53,352 | 87,096 | 154,632 | 289,752 |

| gemma-2-2b n_mlp | 1024 | 4096 | 8192 | 16258 | 32768 | 65536 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EQPA v1 | 72,664 | 173,944 | 309,064 | 575,194 | 1,119,976 | 2,201,272 |
| EQPA v2 | 53,448 | 154,728 | 289,848 | 555,978 | 1,100,760 | 2,182,056 |

每個 n_mlp 都少了 19,216 個參數（全部在 mapping MLP；fc1 沒變），所以 EQPA 曲線在圖上會整條往左移。
