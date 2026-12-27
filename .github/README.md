# EQPA：Equivariant Quantum Parameter Adaptation

這個 repo 收錄期末專題（量子資訊與計算導論）的**程式碼與實驗結果**，目的是讓別人可以自己重跑、復現報告裡的數字和圖。
報告、筆記和論文 PDF 不在這裡。

**EQPA** 是把 QPA（用 parameterized quantum circuit 產生 LoRA 權重的 parameter-efficient fine-tuning 方法）的 circuit 換成具有對稱性的 E1 ansatz（|+⟩ⁿ 初始態，L × [RZZ chain → RX]），再加上 MLP sharing mapper。
實驗在 **GPT-2** 和 **Gemma-2-2B / gemma-2b** 上用 **WikiText-2** 做 fine-tuning，指標是 test perplexity（PPL）。

## 資料夾

| 路徑 | 內容 |
| --- | --- |
| `experiment/eqpa_fig2/v1/{gpt2, gemma, gemma-2-2b}/` | EQPA v1（沒有 sharing）、QPA、LoRA baseline。**`v1/gpt2` 是建環境的起點**（`setup.sh`、`requirements.txt`、`get_data.sh`）。 |
| `experiment/eqpa_fig2/v2_sharing/{gpt2, gemma-2-2b}/` | EQPA（MLP sharing，s = 0.5），報告的主結果。 |
| `experiment/eqpa_test/` | sweep 與 ablation：`sharing_sweep/`、`rank_sweep/`、`L_sweep/`、`lr_warmup+cosine/`、`s_probe/`、`qpa_sharing/`。 |
| `experiment/qiskit_port/gpt2/` | 主結果的 **Qiskit** 版本（circuit 改用 Qiskit Aer + parameter-shift），附 Qiskit vs TorchQuantum 的數值對照工具。 |
| `experiment/mirror_tie_check/` | mirror tie / loss floor 診斷。 |
| `experiment/bp_variance/` | barren plateau：梯度變異數 vs qubit 數與深度（純 numpy，不需要 GPU）。 |
| `experiment/eqnn_tfim/` | TFIM 上的 equivariant QNN 小實驗（`requirements.txt` 在裡面）。 |
| `experiment/paper_reproduce/` | QPA 論文重現：`QPA_authors_original/`（作者原始碼，未修改）、`lora/charlie_gpt2_lora/`（GPT-2 LoRA baseline）。 |
| `experiment/plot_scripts/`、`tools/` | 只畫圖、不訓練的 script。 |
| `experiment/classmate_ian/` | 組員 Ian 的程式（原樣保留）。 |
| `results/` | 每個實驗的數值結果（CSV、log、summary JSON）。 |
| `figures/` | 報告用的圖（PNG / PDF）。 |
| `20261205_eqpa_result/` | 結果總整理：`result.md`（全部數據）、`data/eqpa_results_summary.json`、`data/runs_json/`（264 個 run 的 summary / epoch metrics / config）。圖號對照見該資料夾的 `README.md`。 |
| `shared_for_classmates/` | 之前分享給同學的精簡版程式（含 `qiskit_code/` demo）。 |

每個實驗 package 裡都有自己的 `README_JOB.md` 或 `README.md`，寫了完整步驟。

## 環境

所有訓練都在 NCHC **Nano4**（Slurm、H200 GPU）上跑。測過的版本：

- Python 3.9.13（`transformers 4.20.0` / `tokenizers 0.12.1` 需要 3.9）
- `torch 2.5.1`（CUDA 12.1）、`transformers 4.20.0`、`datasets 2.19.2`、`numpy 1.26.4`，完整清單見 `experiment/eqpa_fig2/v1/gpt2/requirements.txt`
- `torchquantum 0.1.7`、`qiskit 0.45.0`、`qiskit-aer 0.13.0`、`qiskit_ibm_runtime 0.16.0`
- Gemma 的 package 另外用 `transformers 4.44.2`

## 怎麼重跑

1. **建 base env。** 建一個叫 `lora39` 的 conda env（Python 3.9.13），先 `pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121`，再 `pip install -r experiment/eqpa_fig2/v1/gpt2/requirements.txt`。各 package 的 `setup.sh` 預設在 `~/miniconda3/envs/lora39` 找它。
2. **從 `experiment/eqpa_fig2/v1/gpt2/` 開始。** 把資料夾放到 `~/work/eqpa_fig2/gpt2`，在 login node 跑 `bash setup.sh`。它會建 `.venv`（繼承 `lora39`），裝 TorchQuantum 0.1.7 和 Qiskit，並用 `get_data.sh` 下載 GPT-2 weights（548 MB），再用 SHA256 檢查 weights、tokenizer 和 WikiText-2。WikiText-2 和 tokenizer 已經在 `data/` 裡。
3. **其他 package。** v2_sharing 和 `eqpa_test/*` 的 `setup.sh` 會把 `.venv`、`data` symlink 到 `~/work/eqpa_fig2/gpt2`，所以要先完成第 2 步。路徑如果不同，改 `setup.sh` 開頭的 `OLD=`。
4. **Gemma。** 要先在 Hugging Face 同意 `google/gemma-2-2b`（或 `google/gemma-2b`）的 license，然後 `export HF_TOKEN=...` 再跑 `setup.sh`。token 只從環境變數讀，不會寫進檔案。
5. **送 job。** 每個 package 都是先 `job_quick.sbatch`（幾分鐘的 quick test），再 `job_pack.sbatch <sweep.tsv 的列號…>`（從 0 算）。
6. **畫圖。** 用 package 裡的 `tools/plot_*.py`，或 `experiment/plot_scripts/`。哪張圖對應哪個 script，見 `20261205_eqpa_result/README.md`。

### 在別的 cluster 上跑

- sbatch 和 README 裡的 `<NANO4_USER>`、`<NANO4_ACCOUNT>` 是 placeholder，請換成自己的帳號和計畫代號。`--partition=8gpus` 也要換成你的 cluster 的 partition。
- 不用 Slurm 的話，可以直接跑 `python run.py --quick`（quick test）或 `python run.py --task <n>`（跑 `sweep.tsv` 的第 n 列，從 0 算；其他參數見 `python run.py --help`）。GPT-2 的 quick test 在筆電 CPU 上約 5 分鐘。

## 不在 repo 裡的東西

- model checkpoints（`*.pt`，約 12 GB）、GPT-2 / Gemma weights：由 `get_data.sh` / `setup.sh` 下載。
- 結果的 `*.tgz` 壓縮檔：內容已經解壓在旁邊（`outputs/`、`logs/`、`results/`）。
- `torchquantum-0.1.7.tar.gz`：`setup.sh` 找不到時會自動從 GitHub release 下載。

## 來源

- `experiment/paper_reproduce/QPA_authors_original/`：QPA 作者的原始碼（`CYLphysics/QPA` @ `f98604f`），請依其原始 repo 的授權使用。
- MLP sharing mapper 的構想來自組員 Ian（`experiment/classmate_ian/`）。
