# GPT-2 一般 LoRA：論文第一列重現與安裝說明

本次目標是 `2410.09846v2.pdf` 第 8 頁 Table 2 的第一列：**GPT-2 + LoRA，204,100 個可訓練參數，論文 PPL 1.595**。不使用 QPA、量子電路或超網路。設定依同份 PDF 第 7 頁第 4 節，以及第 16 頁附錄 C 的 Table 4。

## 這次實際執行的設定

| 項目 | 本次設定 | 依據 |
|---|---|---|
| 模型 | Hugging Face 標準 `gpt2`，12 層、hidden size 768、vocab 50,257 | 作者訓練程式 |
| 訓練位置 | 只在 `lm_head` 加入一般 LoRA；凍結所有原始 GPT-2 權重 | 論文第 4 節 |
| LoRA rank | 4 | 第 4.1 節與 Table 2 的 204,100 個參數 |
| α | 8，即 2r；實際縮放 α/r = 2 | Table 4 |
| LoRA dropout | 0.05 | Table 4 的 GPT-2 LoRA 欄 |
| 可訓練參數 | A: 50,257 × 4；B: 4 × 768；合計 204,100 | 與論文正文數量一致 |
| Optimizer | 作者版本的 Transformers AdamW 更新公式 | 原始 `train.py` 與已安裝的 Transformers 4.20.0 |
| AdamW 細節 | betas=(0.9,0.999)，epsilon=1e-6，weight decay=0，bias correction 開啟 | 舊版 Transformers AdamW 預設 |
| Learning rate | 1e-5 | Table 4 |
| Scheduler | 線性衰減；從 1e-5 降至 0 | Table 4 |
| LR warmup | 0 steps | Table 4 |
| 訓練 batch size | 1；不使用梯度累積 | Table 4 |
| Epochs | 3 | Table 4 |
| 訓練總更新數 | 36,718 × 3 = 110,154 | 完整 WikiText-2 raw train split |
| 資料集 | `wikitext` / `wikitext-2-raw-v1` | 作者訓練程式 |
| Tokenization | 每一列獨立，截斷或補齊至 512 tokens；保留空白列 | 作者訓練程式；論文 Table 4 未列長度 |
| 測試 batch size | 2，共 2,179 batches | 作者訓練程式 |
| 精度 | 訓練 FP16 autocast、FP32 權重，未使用 GradScaler；測試 FP32 | 沿用作者訓練程式 |
| 隨機種子 | 2025 | 作者訓練程式 |
| 執行硬體 | NVIDIA GeForce RTX 3060 Laptop GPU，6GB | 本機檢查 |

GPT-2 本體的 attention / embedding / residual dropout 保留模型設定的 0.1。上表 0.05 指**新增的 LoRA 分支**。凍結權重不等於關閉本體的 dropout：訓練用 `train()`，測試用 `eval()`。

原專案 `C:\Users\a0909\source\repos\QPA\train.py` 預設使用 QPA，因此本次沒有直接執行它。本資料夾 `train.py` 以下載資料夾的 `train_GPT2.py` 為基礎，改成預設一般 LoRA、本機資產路徑，加入可訓練參數檢查、進度記錄，並將 dropout 納入續跑設定比對。原始檔案未被覆寫。

作者 `qpa_lora.py` 的一般 LoRA 類別寫的是 dropout 0，且 `LoRAGPT2` 中有將基礎參數設為 `requires_grad=True` 的程式。直接照抄不能保證符合論文。這次採用 **Table 4 的 dropout 0.05**，並依論文敘述凍結全部基礎參數；程式會檢查只有 A、B 可以訓練。

## PPL 如何比較

本次沿用作者公開程式的評估：每列補至 512 tokens，以 EOS 當 padding，**padding 位置仍計入 labels 與 loss**；測試 loss 是各 batch loss 的算術平均，PPL = exp(平均 loss)。attention mask 仍會傳入模型。

這與忽略 padding、串接全文或 sliding-window 的標準 WikiText PPL 不同。比較目標是論文的 1.595，但不能只因超參數相同就保證結果完全相同；論文也沒有交代所有資料處理細節。本次明確記錄沿用公開程式的部分。短測 PPL 不是重現結果，應看完整第 3 輪測試值；不依測試集挑選最佳 checkpoint。

## 本機已完成的準備

已使用現有可運作環境：

```text
Python 3.9.13
PyTorch 2.5.1+cu121
Transformers 4.20.0
Datasets 2.19.2
NumPy 1.26.4
GPU: RTX 3060 Laptop GPU
```

本次重用原 QPA 資料夾的 Python 環境，但一般 LoRA 模式**不匯入 TorchQuantum，也不需要 Qiskit**。既有模型與資料已複製至本資料夾 `assets/`；訓練不需要下載資料，也不會修改原始快取。來源、資料筆數與 SHA256 記錄在 `asset_manifest.json`。

```text
assets/gpt2/                      GPT-2 模型、設定與 tokenizer
assets/wikitext-2-raw-v1/          train 36,718 / validation 3,760 / test 4,358
train.py                         本次訓練程式
run.ps1                          固定本次設定的啟動指令
status.ps1                       查看進度
requirements.txt                 一般 LoRA 所需套件
runs/smoke/                      短測記錄；不是正式結果
runs/full/                       正式訓練、每輪 checkpoint、最後結果
training.log                     正式執行記錄
```

## 從乾淨環境安裝

本機正在跑的工作已能使用現有環境，**不用在訓練途中重新安裝**。以下供日後重建。這組舊版 Transformers 的 Tokenizers 套件請搭配 Python 3.9 64 位元。

1. 安裝 Python 3.9.13 64-bit 與支援 CUDA 的 NVIDIA 驅動。Python 安裝程式可從 [Python 官方下載頁](https://www.python.org/downloads/release/python-3913/) 取得。本次已驗證 NVIDIA driver 595.79 + CUDA PyTorch 12.1 可運作；不用另外安裝 CUDA Toolkit。

2. 開啟 PowerShell，進入本資料夾，建立獨立環境：

```powershell
Set-Location 'C:\Users\a0909\Documents\Codex\2026-11-15\new-chat-2\outputs\gpt2-lora-reproduction'
$python39 = 'C:\Users\a0909\AppData\Local\Programs\Python\Python39\python.exe'
& $python39 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

若 Python 3.9 裝在其他位置，請修改 `$python39`。安裝套件需要網路，已備妥的 `assets/` 不需重新下載。

3. 確認 GPU：

```powershell
nvidia-smi
& .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

應看到 `2.5.1+cu121`、`True`、RTX 3060 Laptop GPU。

## 執行

**已有正式工作在跑時，請勿同時再啟動第二份。** 正式目錄非空時，新工作也會拒絕覆寫。

前景執行，保留 PowerShell 視窗：

```powershell
.\run.ps1
```

`run.ps1` 優先使用本資料夾 `.venv`；沒有時使用本機既有 QPA `.venv`。也可明確指定：

```powershell
.\run.ps1 -Python 'C:\Users\a0909\source\repos\QPA\.venv\Scripts\python.exe'
```

由一般 Windows PowerShell 啟動背景程序可用 `.\run.ps1 -Background`。Codex 工具環境可能會在命令結束時回收子程序，因此本次正式訓練使用持續執行的命令工作階段。請保持電腦開機、接上電源並避免睡眠。

實際訓練參數如下（`run.ps1` 同時設定離線模式，CPU 運算執行緒為 4）：

```powershell
& 'C:\Users\a0909\source\repos\QPA\.venv\Scripts\python.exe' -u .\train.py --no-qpa --epochs 3 --rank 4 --dropout 0.05 --learning-rate 1e-5 --train-batch-size 1 --eval-batch-size 2 --seq-length 512 --seed 2025 --log-every 100 --output-dir runs/full
```

短測使用獨立目錄，不接續進正式工作：

```powershell
& 'C:\Users\a0909\source\repos\QPA\.venv\Scripts\python.exe' -u .\train.py --no-qpa --smoke --warmup-steps 10 --measure-steps 30 --eval-steps 10 --output-dir runs/smoke_new
```

此處 `--warmup-steps` 只是**短測測速前的實際更新次數**，不是 learning-rate warmup；正式訓練 LR warmup 始終為 0。

## 進度、結果與續跑

```powershell
.\status.ps1
Get-Content .\training.log -Tail 20
Get-Content .\runs\full\run_config.json
```

`progress.json` 每 100 次更新記錄一次；執行測試時，訓練進度暫時不變是正常的。

- `run_config.json`：完整設定、GPU、套件版本、程式雜湊、可訓練參數名稱。
- `epoch_metrics.json`：每一輪完整測試 loss / PPL。
- `checkpoint_epoch_001.pt` 等：每輪完成測試後存檔。
- `checkpoint_latest.pt`：最近完成的一輪，含 A/B、optimizer、scheduler、隨機數狀態。
- `adapter_final.pt`：最後的 LoRA A/B 權重；不含 GPT-2 本體。
- `summary.json`：完成後產生，`status=COMPLETE`，看 `final_test_perplexity`。

若中斷且已完成至少一輪，可從最近完成的 epoch 續跑：

```powershell
.\run.ps1 -Resume
```

續跑必須使用相同程式、模型、資料與設定。尚未完成的一輪不會保留。第一輪 checkpoint 產生前若中斷，需使用新的輸出目錄重新開始。

## 已通過的檢查

短測完成 40 次訓練更新和 10 個測試 batches，檢查通過：CUDA 可用、只有 204,100 個 LoRA 參數可訓練、梯度有限且非零、A/B 確實更新、測試可執行、GPU 記憶體足夠。短測中 PyTorch 最大配置記憶體約訓練 0.74 GiB、測試 1.18 GiB；不包含桌面與其他程式使用的顯示記憶體。

短測初估完整訓練加測試約 2.13 小時，僅供參考；正式執行耗時會隨溫度、電源與電腦負載變動。完整訓練完成前，不宣稱已重現論文的 PPL。
