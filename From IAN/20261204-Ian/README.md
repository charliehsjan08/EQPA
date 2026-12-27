# Gemma 2 2B｜LoRA、QPA、EQPA 在 NANO4 的 8 卡實驗

本文件對應 `experiments(20261204-090711).py` 與 `lora_models(20261204-090710).py`。執行時分別命名為 `experiments.py`、`lora_models.py`，並與支援多卡的 `utility.py` 放在同一目錄。環境需有支援 Gemma 2 的 Transformers、CUDA 版 PyTorch、Datasets 與 NumPy，QPA／EQPA 另需 TorchQuantum。以下指令以 NANO4 **同一個節點的 8 張 H200** 為目標。 [國網中心 NANO4 規格](https://www.nchc.org.tw/Message/MessageView?id=4996&mid=46)

## 評估修正與初始化

- **連續評估多個 benchmark。** 原先第一個 benchmark 結束後，`score = metrics.get(...)` 把同名的 `score()` 評估函式覆蓋成浮點數，下一個 benchmark 因此發生 `TypeError: 'float' object is not callable`。現在用 `value` 紀錄要印出的分數。這一處修正同時涵蓋 base model、adapter、單行程與多行程評估。
- **CPT／IFT 的 QPA 和 EQPA 採用與本專案 plain LoRA 相同的 A/B 初始分布。** 每個 block 投影的 A 與 B 分別以 `torch.randn(...) * 0.01` 抽樣，元素的初始標準差為 0.01。各方法沿用自己的 rank，因此矩陣形狀可以不同。
- **量子 hypernetwork 從第一步就能學到修正。** 把 A/B 合寫成向量時，實際使用的 factors 為 `Gaussian 初始 factors + 當前生成值 − 初始生成值`。QPA 的當前值與參考值使用同一次 forward 抽到的 basis 特徵。初始參考與 Gaussian factors 存為不可訓練的 buffers，參數預算維持原值。EQPA 的 even／odd sharing 作用於生成的修正量，完整 A/B 的 Gaussian 初始部分可能打破鏡像對稱。
- **適用範圍與續跑。** 新開的 CPT／IFT run 自動啟用這項初始化，`run_config.json` 記錄 `gaussian_block_init: true`。舊 checkpoint 按原先初始化方式繼續，`--train-mode default` 的 `lm_head` 路徑沿用原設定。CPT／IFT 的 Gemma 2 2B presets 仍套用至 26 層的 182 個投影，QPA 為 rank 4、電路深度 4，EQPA 為 rank 16、深度 8、sharing 0.75。

修正與初始化已用本機測試驗證。測試涵蓋連續 benchmark 的控制流程、初始 factors、第一次 backward 的量子梯度與新舊 checkpoint 讀取。量子測試用的是 TorchQuantum API 測試替身，最新版尚無 NANO4 8 卡實測。

## 8 卡 batch 設定

`--gpu 8` 會在看得到 8 張 CUDA 卡的單一節點自動啟動 8 個 workers。每張卡各有一份模型。程式先把 `--train-batch-size` 指定的全域 batch 分給 8 張卡，再用 `--microbatch-size` 限制每卡每次 forward/backward 的序列數。

| 訓練組別 | 全域 batch | 指定 microbatch 上限 | 每卡實際 microbatch 上限（完整 batch） | 序列長度上限 |
| --- | ---: | ---: | ---: | ---: |
| StarCoder-Python、OpenWebMath、Magicoder | 192 | 32 | 24 | 4096 |
| MetaMathQA | 768 | 128 | 96 | 1024 |

兩組在序列都填到長度上限時，每卡一次都可能處理 **98,304 個序列位置**。先前在 H200 測的是 microbatch 8、序列上限 1024，EQPA 約用了 70 GB 顯存。因此下列大 microbatch 的指令**應先做短測**，尤其 CPT 的長序列可能造成 OOM。若顯存不足，可保留全域 batch，將 1024 序列先降到 microbatch 8，4096 序列可先從 1–2 測起。每張卡會分次累積梯度，再做一次全域更新。降低 microbatch 後要重新量吞吐量，因為 QPA／EQPA 每次訓練 forward 都會生成 factors。 [H200 顯存規格](https://www.nvidia.com/en-us/data-center/h200/)

## 8×H200 完整 run 工時估算

以下為**每個 run 獨佔 8 張 H200** 的牆鐘工時。區間含 15% 的例行 held-out loss 與 checkpoint I/O 預留。排隊、首次資料前處理及另外啟動的 benchmark 評估另計。

| 資料集 | 訓練量假設 | LoRA（小時） | QPA（小時） | EQPA（小時） |
| --- | --- | ---: | ---: | ---: |
| StarCoder-Python CPT | 1 epoch，200 億 input tokens | 130–290 | 260–650 | 420–1,120 |
| OpenWebMath CPT | 1 epoch，200 億 input tokens | 120–250 | 230–570 | 380–970 |
| Magicoder IFT | 16 epochs，約 11.7 億 input tokens | 13–33 | 32–75 | 56–130 |
| MetaMathQA IFT | 16 epochs，約 16.5 億 input tokens | 14–20 | 31–39 | 52–63 |

**估算基準。** Nano4 單張 H200 的 MetaMathQA smoke test（batch 32、microbatch 8、序列上限 1024）量到 LoRA、QPA、EQPA 約 1.5、3.3、5.6 秒／update。推估時，LoRA 耗時依每卡含 padding 的序列位置數換算，QPA／EQPA 相對 LoRA 的額外耗時依每次 update 的 microbatch 次數換算。假設舊短測每批補齊至 800–1,000 tokens，長度 4096 時每個序列位置的運算耗時增加 20–45%，八卡效率為 75–85%。顯存預算以 4096 設定每卡 microbatch 1–2、MetaMathQA 每卡 8 估算。Magicoder 每批暫估補齊至 3,072–4,096 tokens。

**CPT 資料量。** 目前程式按文件切窗，並將同一個全域 batch 補齊至最長序列。切窗後每筆有效 input tokens 暫估為 StarCoder-Python 1,300–1,650、OpenWebMath 1,500–1,850，以此換算完整訓練的 update 數。OpenWebMath 原始規模約 147 億 tokens，表中依論文做法，以重複部分資料後的 200 億 tokens 估算。正式執行前，以 Gemma tokenizer 和實際前處理結果核對訓練量。 [訓練資料與規模](https://arxiv.org/html/2405.09673v2) · [StarCoder-Python 語料統計](https://manuelfay.github.io/web-thesis/chapters/croissant-appendix/) · [OpenWebMath 語料統計](https://arxiv.org/abs/2310.06786)

工時以 `總 update 數 × 估計秒數／update × 1.15 ÷ 3600` 計算。全 12 組依序使用同一組 8 卡，合計約 **1,740–4,210 小時**，即 **13,900–33,700 GPU-hours**。正式排程前，以目標序列長度和可穩定執行的 microbatch 做八卡短測，再用實測的有效 input tokens/s 更新工時。

## 訓練指令

把下列四個變數改成實際的本機 DatasetDict 目錄。若模型不在預設 `~/Desktop/LLM Models/Gemma2-2B`，在訓練指令加上 `--model-path "/實際/Gemma2-2B"`。短測可加 `--smoke`，正式訓練則省略。下列指令保留指定的 batch、microbatch 和 8 卡設定。

```bash
STAR_CODER="/path/to/starcoder-python"
OPEN_WEB_MATH="/path/to/openwebmath"
MAGICODER="/path/to/magicoder-evol-instruct-110k"
METAMATH="/path/to/metamathqa"
```

### LoRA

```bash
python experiments.py --model gemma2 --adapter lora --train starcoder-python --train-mode cpt \
  --train-batch-size 192 --microbatch-size 32 --grad-clip 1.0 \
  --seq-length 4096 --batched-optimizer \
  --gpu 8 --dataset "$STAR_CODER"

python experiments.py --model gemma2 --adapter lora --train openwebmath --train-mode cpt \
  --train-batch-size 192 --microbatch-size 32 --grad-clip 1.0 \
  --seq-length 4096 --batched-optimizer \
  --gpu 8 --dataset "$OPEN_WEB_MATH"

python experiments.py --model gemma2 --adapter lora --train magicoder-evol-instruct-110k --train-mode ift \
  --epochs 16 --train-batch-size 192 --microbatch-size 32 --grad-clip 1.0 \
  --seq-length 4096 --batched-optimizer \
  --gpu 8 --dataset "$MAGICODER"

python experiments.py --model gemma2 --adapter lora --train metamathqa --train-mode ift \
  --epochs 16 --train-batch-size 768 --microbatch-size 128 --grad-clip 1.0 \
  --seq-length 1024 --batched-optimizer \
  --gpu 8 --dataset "$METAMATH"
```

### QPA

```bash
python experiments.py --model gemma2 --adapter qpa --train starcoder-python --train-mode cpt \
  --train-batch-size 192 --microbatch-size 32 --grad-clip 1.0 \
  --seq-length 4096 --batched-circuits --batched-optimizer --circuit-batch-blocks 4 \
  --gpu 8 --dataset "$STAR_CODER"

python experiments.py --model gemma2 --adapter qpa --train openwebmath --train-mode cpt \
  --train-batch-size 192 --microbatch-size 32 --grad-clip 1.0 \
  --seq-length 4096 --batched-circuits --batched-optimizer --circuit-batch-blocks 4 \
  --gpu 8 --dataset "$OPEN_WEB_MATH"

python experiments.py --model gemma2 --adapter qpa --train magicoder-evol-instruct-110k --train-mode ift \
  --epochs 16 --train-batch-size 192 --microbatch-size 32 --grad-clip 1.0 \
  --seq-length 4096 --batched-circuits --batched-optimizer --circuit-batch-blocks 4 \
  --gpu 8 --dataset "$MAGICODER"

python experiments.py --model gemma2 --adapter qpa --train metamathqa --train-mode ift \
  --epochs 16 --train-batch-size 768 --microbatch-size 128 --grad-clip 1.0 \
  --seq-length 1024 --batched-circuits --batched-optimizer --circuit-batch-blocks 4 \
  --gpu 8 --dataset "$METAMATH"
```

### EQPA

```bash
python experiments.py --model gemma2 --adapter eqpa --train starcoder-python --train-mode cpt \
  --train-batch-size 192 --microbatch-size 32 --grad-clip 1.0 \
  --seq-length 4096 --batched-circuits --batched-optimizer --circuit-batch-blocks 4 \
  --gpu 8 --dataset "$STAR_CODER"

python experiments.py --model gemma2 --adapter eqpa --train openwebmath --train-mode cpt \
  --train-batch-size 192 --microbatch-size 32 --grad-clip 1.0 \
  --seq-length 4096 --batched-circuits --batched-optimizer --circuit-batch-blocks 4 \
  --gpu 8 --dataset "$OPEN_WEB_MATH"

python experiments.py --model gemma2 --adapter eqpa --train magicoder-evol-instruct-110k --train-mode ift \
  --epochs 16 --train-batch-size 192 --microbatch-size 32 --grad-clip 1.0 \
  --seq-length 4096 --batched-circuits --batched-optimizer --circuit-batch-blocks 4 \
  --gpu 8 --dataset "$MAGICODER"

python experiments.py --model gemma2 --adapter eqpa --train metamathqa --train-mode ift \
  --epochs 16 --train-batch-size 768 --microbatch-size 128 --grad-clip 1.0 \
  --seq-length 1024 --batched-circuits --batched-optimizer --circuit-batch-blocks 4 \
  --gpu 8 --dataset "$METAMATH"
```

## 評估指令與續跑

`--run-dir` 指向含 `run_config.json` 和 `checkpoints/` 的訓練輸出目錄。QPA／EQPA 評估使用存好的 A/B 做 LoRA 推論。預設資料根目錄為 `~/Desktop/datasets`，可用 `--datasets-dir "/實際資料根目錄"` 覆寫。

```bash
RUN_DIR="/path/to/training-run"

# HumanEval 需要 Docker Engine，並先準備 python:3.9-slim
python experiments.py --eval humaneval --gpu 8 --run-dir "$RUN_DIR"

python experiments.py --eval gsm8k hellaswag winogrande arc-challenge --gpu 8 --run-dir "$RUN_DIR"
```

HumanEval 需要每個評估 worker 都能存取 Docker 與本機的 `python:3.9-slim` 映像。先在允許 Docker 的機器確認 `docker image inspect python:3.9-slim` 可執行。若 NANO4 環境未提供 Docker，HumanEval 可移到有 Docker 的機器另跑。

本版 CPT 的 checkpoint 間距是 **每 1%**，全量 run 最多有 **100 份**里程碑存檔，16-epoch IFT 則有 16 份。各 benchmark 指令會評估所有找到的對應存檔。可先量單一 checkpoint 的各 benchmark 工時，再以「存檔數 × 每份評估耗時」加到訓練表。HumanEval 預設每份存檔為 164 題 × 50 個 samples，完整 CPT 評估的生成與測試成本應另外估算。若要畫遺忘曲線，目前程式的自動 baseline 路徑仍會回傳空值，請用相同 benchmark 設定另評估未掛 adapter 的 Gemma 2 2B。

Ctrl+C 會在安全邊界保存進度。續跑可使用 `python experiments.py --resume "/path/to/checkpoint_interrupted_training.pt"` 或對應的 `checkpoint_interrupted_evaluation.pt`。續跑使用存檔時的 GPU 數。用 `--run-dir` 新開評估時可選用不同的 GPU 數。

