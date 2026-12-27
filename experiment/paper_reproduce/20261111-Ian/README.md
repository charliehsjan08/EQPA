# GPT-2 QPA-LoRA 實驗

`train_GPT2.py` 使用 WikiText-2 微調 GPT-2。基礎模型權重固定，只訓練輸出層 `lm_head` 的 adapter。預設使用 QPA-LoRA，加入 `--no-qpa` 可跑一般 LoRA 對照組。

## 執行順序

1. **準備環境。** 依照Github指示安裝repository。本次提供的訓練腳本為 `train_GPT2.py`，放在repository資料夾，與 `qpa_lora.py` 同一層。 [作者的安裝說明](https://github.com/CYLphysics/QPA#installation-of-qpa-environment)

注意：依照指示下載torchquantum之後，在repository資料夾內會有一個torchquantum資料夾。其中還有一個torchquantum資料夾，需要把他從裡面拿出來，放到跟`train_GPT2.py`，`qpa_lora.py` 同一層，不然會出問題。

2. **下載模型和資料。** 把下述兩個腳本放在repository資料夾並更改內容：把 `model_install.py` 的 `model_root` 改為你想存放模型的地方，把 `dataset_install.py` 的 `dataset_path` 改為你想存放dataset的地方。下載模型時可能需要 Hugging Face 登入與存取權限，要去他們網站用。

   ```bash
   hf auth login
   python model_install.py
   python dataset_install.py
   ```

3. **先短測，再正式訓練。** `--smoke` 預設先跑 10 次暖機更新，再計時 100 次訓練更新及 10 個測試batch。確認 `summary.json` 的 `status` 為 `PASS` 後，移除 `--smoke` 跑正式訓練。跑一般 LoRA 時，在對應命令加上 `--no-qpa`。

   ```bash
   python -u train_GPT2.py --smoke
   python -u train_GPT2.py --no-qpa
   ```

注意：在`train_GPT2.py`的74及75行要把模型及dataset路徑改成先前所設的路徑，或是直接在bash裡面設參數。在修改時可以順便在parse_args()內看看可以修改的參數。

4. **結果。** 預設輸出在 `runs/`，QPA 資料夾名稱含 `L8_r4_n_mlp2048` 等設定，也可用 `--output-dir` 指定新目錄。`run_config.json` 中有設定與可訓練參數量。`summary.json` 中有執行耗時（`elapsed_to_report_seconds`）和正式訓練的最終測試困惑度（`final_test_perplexity`）。在使用時記得要將qpa環境開啟。

## 常用參數

- `--qnn-depth 8 --rank 4 --chunk-size 2048` 分別設定電路深度 `L`、LoRA rank `r`、每個區塊產生的權重數 `n_mlp`。正式訓練預設 3 個 epoch，學習率為 `1e-5`。
- 正式訓練中斷後，用 `--resume 路徑/checkpoint_latest.pt` 從已完成的 epoch 接續，並沿用原本的參數與模式。
- 目前一般 LoRA 的 dropout 為 `0.0`，論文表 4 的 GPT-2 LoRA 設定為 `0.05`。
