# Gemma 2 2B 的 LoRA、QPA、EQPA 訓練與評估

這次更新把 Gemma 2 2B 的 CPT（持續預訓練）與 IFT（指令微調）改為在 **26 個 decoder block 的 182 個投影矩陣**上訓練 adapter。同一種訓練模式下，LoRA、QPA、EQPA 的可訓練參數總量相差至多 **156 個**。本文的 preset 與指令對應 2026-12-03 提供的三支程式。

## 一、三支程式的更新

| 檔案 | 用途與更新 |
| --- | --- |
| `experiments.py` | 選擇模型、adapter、資料集與訓練模式，支援 `--gpu` 資料平行、microbatch、梯度裁剪、批次 optimizer、訓練與評估分開執行，並記錄 token 數、訓練指標和 checkpoint。 |
| `lora_models.py` | 定義 GPT-2／Gemma 2 的 `lm_head` adapters 與 Gemma 2 2B 的七投影 presets。QPA／EQPA 可跨 decoder blocks 批次模擬同寬電路。 |
| `utility.py` | 處理 NCCL 梯度同步、checkpoint、RNG 與 Ctrl+C 續跑。在 CUDA 模式下依可用 VRAM 配置凍結權重，將其餘 block 權重留在 RAM，需要運算時再傳入 GPU。 |

- `--train-mode default` 是省略此旗標時的設定，沿用 GPT-2 或 Gemma 2 的 `lm_head` adapter。`cpt` 和 `ift` 選用 Gemma 2 2B 的 block presets，凍結 backbone、embedding、normalization 與輸出頭。訓練時若看到 `Gemma lm_head cross-entropy uses 64-token chunks`，該行描述輸出頭的 loss 計算方式。查看 `run_config.json` 的 `target_module` 可確認 adapter 位置。
- `--gpu N` 指定此次訓練或評估使用的 GPU 總數。省略時預設 1，`--gpu 1` 沿用單卡的 CUDA placement 與 RAM offload。多卡模式使用支援 NCCL 的 PyTorch，每張卡各有一份模型並處理全域 batch 的一部分。評估時也會分派資料或題目，再合併各 GPU 的結果。可用 `CUDA_VISIBLE_DEVICES` 控制每台節點可見的 GPU。
- `--train-batch-size` 是所有 GPU 每次 optimizer update 合計處理的序列數。`--microbatch-size` 是每張 GPU 每次 forward/backward 最多處理的序列數。程式依有效的 causal target tokens 加權累積梯度，跨 GPU 合併後再套用 `--grad-clip 1.0` 並更新參數。省略 `--grad-clip` 時不裁剪。
- `--batched-optimizer` 用 PyTorch foreach 將既有 AdamW 的張量操作分批，減少小型 GPU 操作的啟動開銷。以下指令使用程式預設的 `1e-5` 峰值學習率及線性衰減。加上 `--lr-schedule cosine` 時，預設線性 warmup 比例為 CPT 3%、IFT 10%，可用 `--learning-rate`、`--warmup-ratio` 調整。
- `--batched-circuits --circuit-batch-blocks 4` 在最多四個相鄰 decoder blocks 內，依 qubit 數分組並批次計算各電路的 statevector。完整四層窗口中，QPA 分成 8 個 3-qubit 與 20 個 4-qubit 電路，EQPA 分成 16 個 5-qubit 與 12 個 6-qubit 電路。各投影保有自己的可訓練角度、statevector 和 A/B。這個旗標批次化同一張 GPU 上的電路計算。
- 權重無法全部常駐 VRAM 時，`utility.py` 保留能放下的凍結 blocks，再透過 staging buffers 傳輸其他 blocks。這能減少顯存需求，RAM、activation 或暫存空間仍可能成為限制。先前筆電測試中，EQPA 跨 block 電路批次化使約 16–17 s/update 降至 4.5–5.0 s/update，GPU 利用率約從 30–50% 升至 50–80%。這組數字來自 RTX 3050 上的小批、短序列測試。

## 二、每個 decoder block 的 presets

表中的「參數」只計可訓練的 adapter 參數。CPT 與 IFT 各自將相同 preset 套用至 26 層。三種方法都使用 `alpha = 2r`，Gemma 2 的 adapter dropout 預設為 0。

- **LoRA** 直接訓練 A 與 B，rank 按投影而定。
- **QPA** 每個投影使用一個子網，固定 `rank=4`、`qnn_depth=4`、`temperature=0`，以 RY＋CNOT 電路與 dense mapper 生成 A/B。
- **EQPA** 每個投影使用一個子網，固定 `rank=16`、`qnn_depth=8`、`sharing=0.75`、`temperature=0`。採用從 `|+⟩` 初始化的 RZZ＋RX 電路，mapper 以 even 與 odd 通道重建互補索引的權重區塊 $z_i=E+O$、$z_{\bar{i}}=E-O$。`sharing=0.75` 是 even 通道的比例。執行下列 CPT／IFT 指令時由程式自動選 rank、depth 與各投影的 chunk size。

### CPT

| 投影 | 權重尺寸（輸出 × 輸入） | LoRA rank | LoRA 參數 | QPA chunk / qubits | QPA 參數 | EQPA chunk / qubits | EQPA 參數 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q_proj` | 2048 × 2304 | 23 | 100,096 | 1865 / 4 | 100,089 | 2298 / 5 | 100,106 |
| `k_proj` | 1024 × 2304 | 32 | 106,496 | 2060 / 3 | 106,488 | 2492 / 5 | 106,508 |
| `v_proj` | 1024 × 2304 | 32 | 106,496 | 2060 / 3 | 106,488 | 2492 / 5 | 106,508 |
| `o_proj` | 2304 × 2048 | 23 | 100,096 | 1865 / 4 | 100,089 | 2298 / 5 | 100,106 |
| `gate_proj` | 9216 × 2304 | 16 | 184,320 | 4418 / 4 | 184,338 | 4848 / 6 | 184,304 |
| `up_proj` | 9216 × 2304 | 16 | 184,320 | 4418 / 4 | 184,338 | 4848 / 6 | 184,304 |
| `down_proj` | 2304 × 9216 | 15 | 172,800 | 4068 / 4 | 172,788 | 4499 / 6 | 172,787 |
| **26 層總計** | | | **24,820,224** | | **24,820,068** | | **24,820,198** |

### IFT

| 投影 | 權重尺寸（輸出 × 輸入） | LoRA rank | LoRA 參數 | QPA chunk / qubits | QPA 參數 | EQPA chunk / qubits | EQPA 參數 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q_proj` | 2048 × 2304 | 23 | 100,096 | 1865 / 4 | 100,089 | 2298 / 5 | 100,106 |
| `k_proj` | 1024 × 2304 | 32 | 106,496 | 2060 / 3 | 106,488 | 2492 / 5 | 106,508 |
| `v_proj` | 1024 × 2304 | 32 | 106,496 | 2060 / 3 | 106,488 | 2492 / 5 | 106,508 |
| `o_proj` | 2304 × 2048 | 23 | 100,096 | 1865 / 4 | 100,089 | 2298 / 5 | 100,106 |
| `gate_proj` | 9216 × 2304 | 12 | 138,240 | 3021 / 4 | 138,237 | 3452 / 6 | 138,236 |
| `up_proj` | 9216 × 2304 | 12 | 138,240 | 3021 / 4 | 138,237 | 3452 / 6 | 138,236 |
| `down_proj` | 2304 × 9216 | 12 | 138,240 | 3022 / 4 | 138,270 | 3451 / 6 | 138,203 |
| **26 層總計** | | | **21,525,504** | | **21,525,348** | | **21,525,478** |

LoRA 參數數目為 `rank × (d_in + d_out)`。量子 adapter 以相同公式算出需生成的 A/B 元素數，再按 chunk size 決定 chunk 數與 qubit 數，訓練時只計電路、mapper、readout 的參數。實際執行時可用 `run_config.json` 的 `projection_settings` 和 `trainable_parameters` 核對。

## 三、NANO4／32 張 H200 工時估算

NANO4 每台 H200 節點有 8 張 GPU，32 張等於 4 台節點。H200 每張有 141 GB 顯存。使用第四節的 `torchrun` 啟動方式，可讓同一次 `--gpu 32` 訓練或評估跨 4 台節點執行。下表以 32 卡訓練估算每次 run 的牆鐘時間。[國網中心 NANO4 規格](https://www.nchc.org.tw/Message/MessageView?id=4996&mid=46) · [NVIDIA H200 規格](https://www.nvidia.com/en-us/data-center/h200/)

| 每次 run | 訓練 input tokens | LoRA | QPA | EQPA |
| --- | ---: | ---: | ---: | ---: |
| StarCoder-Python CPT，1 epoch | 200 億 | 約 15.3–54.3 小時 | 約 16.9–76.0 小時 | 約 18.4–92.2 小時 |
| OpenWebMath CPT，1 epoch，已補至 200 億 | 200 億 | 約 15.3–54.3 小時 | 約 16.9–76.0 小時 | 約 18.4–92.2 小時 |
| Magicoder IFT，16 epochs | 約 11.68 億 | 約 1.0–5.0 小時 | 約 1.2–7.0 小時 | 約 1.3–8.5 小時 |
| MetaMathQA IFT，16 epochs | 約 16.48 億 | 約 1.5–7.0 小時 | 約 1.6–9.8 小時 | 約 1.8–11.9 小時 |

這些區間是容量規劃情境，**沒有 32 卡實測**。計算採用 `工時（秒）≈ T × F / (32 × P × f) × m × b`。其中 `T` 是不含 padding 的 input tokens，`F` 是每個 padded token 約 13 GFLOPs（長序列 CPT）或 11 GFLOPs（IFT）的訓練計算量級，`P` 是假設的每卡有效吞吐 80–180 TFLOP/s，`f` 是有效 token 比例（CPT 0.65–0.90、IFT 0.35–0.65）。這些是假設值，已將跨節點同步等基礎開銷反映於 `P`，未使用 H200 的稀疏理論峰值。相對 LoRA 的 adapter 開銷倍率 `m` 暫取 QPA 1.10–1.40、EQPA 1.20–1.70，會隨 padding、序列長度與電路成本改變。預留倍率 `b=1.10–1.25` 用於例行 held-out 驗證、存檔等。排隊、初次資料前處理、個別 cooldown 重訓及另行執行的 benchmarks 應另外計時。兩種 CPT 使用同一情境參數，實際 padding 與資料讀取吞吐可不同。200 億 tokens 是估算情境。`--train-mode cpt` 會完整處理所提供資料的訓練切分一輪，實際 token 數由資料、Gemma tokenizer 和切窗決定。

32 卡設定維持全域 batch 192／768 時，每卡分到 6／24 個序列，分別對應指令中的 microbatch 6／24。上表假設這些 per-rank microbatch 可在 H200 上執行。正式申請前應用目標序列長度與 batch 實測顯存、跨節點同步、資料吞吐與 resume，並用 `訓練總 input tokens ÷ 全部 ranks 合計的有效 tokens/s` 更新工時。若必須下調每卡 microbatch，可以透過梯度累積維持全域 batch。用 32 張 GPU 同時跑多個獨立單卡 jobs 時，每個 run 的工時應用單卡實測重算。

單獨的 benchmark 評估可先測一份 checkpoint，再乘以需評估的 checkpoint 數。本版完整 CPT 每 1% 存一份，共 100 份。IFT 16 epochs 有 16 份。例如 HumanEval 每份存檔預設生成 164 × 50 = 8,200 份程式，再由 Docker 執行測試。GPU-hours 依分配卡數乘以牆鐘小時估算。

## 四、環境與訓練指令

將附件三支程式分別命名為 `experiments.py`、`lora_models.py`、`utility.py`，放在同一目錄。用同一個 Python 環境安裝 PyTorch、Transformers、Datasets、NumPy，QPA／EQPA 另需 TorchQuantum。Gemma 2 需使用支援 `Gemma2ForCausalLM` 的 Transformers，例如 4.44.2。若 conda 啟用後仍呼叫到其他環境，可用 `QPA_PYTHON="$HOME/anaconda3/envs/qpa/bin/python"` 並把指令的 `python` 改成 `"$QPA_PYTHON"`。

先把下列路徑換成實際位置。四個訓練路徑須指向 `datasets.save_to_disk` 產生的本機 DatasetDict 目錄。如果 Gemma 2 2B checkpoint 不在預設的 `~/Desktop/LLM Models/Gemma2-2B`，請在訓練指令加上 `--model-path "/實際/Gemma2-2B/目錄"`。加 `--smoke` 可先跑小規模檢查，訓練下列全量設定時省略。

```bash
STAR_CODER="/實際路徑/starcoder-python"
OPEN_WEB_MATH="/實際路徑/openwebmath"
MAGICODER="/實際路徑/magicoder-evol-instruct-110k"
METAMATH="/實際路徑/metamathqa"
```

### NANO4 跨節點啟動

以下訓練、評估及續跑指令均使用 `--gpu 32`。如果單一節點有 32 張可見 GPU，`python experiments.py` 會自動啟動該節點的 workers。NANO4 的 32 張 H200 分布在 4 台節點，請在作業配置的每台節點各啟動一次 `torchrun`。以下以相同 Python 環境的 `python -m torch.distributed.run` 啟動。4 台節點各 8 個 workers，總數與 `--gpu 32` 相符。[PyTorch 2.8 的 torchrun 文件](https://docs.pytorch.org/docs/2.8/elastic/run.html#fault-tolerant-fixed-sized-number-of-workers-no-elasticity-tolerates-3-failures)

在每台節點設定相同的 `QPA_JOB_ID` 和 `QPA_RENDEZVOUS`，並使用相同的模型、資料與共享輸出路徑。`QPA_JOB_ID` 可使用排程作業 ID，`QPA_RENDEZVOUS` 請填其中一台已分配節點的主機名稱與可用連接埠。選定一條訓練、評估或續跑指令，將它開頭的 `python experiments.py` 換成 `"${QPA_LAUNCH[@]}" experiments.py`，並在 4 台節點使用相同的程式參數。

```bash
QPA_JOB_ID="填入同一個排程作業 ID"
QPA_RENDEZVOUS="填入已分配節點的主機名稱:29400"
QPA_LAUNCH=(python -m torch.distributed.run --nnodes=4 --nproc-per-node=8
  --rdzv-backend=c10d --rdzv-id="$QPA_JOB_ID" --rdzv-endpoint="$QPA_RENDEZVOUS")
```

### LoRA

```bash
python experiments.py --model gemma2 --adapter lora --train starcoder-python --train-mode cpt \
  --train-batch-size 192 --microbatch-size 6 --grad-clip 1.0 \
  --seq-length 4096 --batched-optimizer \
  --gpu 32 --dataset "$STAR_CODER"

python experiments.py --model gemma2 --adapter lora --train openwebmath --train-mode cpt \
  --train-batch-size 192 --microbatch-size 6 --grad-clip 1.0 \
  --seq-length 4096 --batched-optimizer \
  --gpu 32 --dataset "$OPEN_WEB_MATH"

python experiments.py --model gemma2 --adapter lora --train magicoder-evol-instruct-110k --train-mode ift \
  --epochs 16 --train-batch-size 192 --microbatch-size 6 --grad-clip 1.0 \
  --seq-length 4096 --batched-optimizer \
  --gpu 32 --dataset "$MAGICODER"

python experiments.py --model gemma2 --adapter lora --train metamathqa --train-mode ift \
  --epochs 16 --train-batch-size 768 --microbatch-size 24 --grad-clip 1.0 \
  --seq-length 1024 --batched-optimizer \
  --gpu 32 --dataset "$METAMATH"
```

### QPA

```bash
python experiments.py --model gemma2 --adapter qpa --train starcoder-python --train-mode cpt \
  --train-batch-size 192 --microbatch-size 6 --grad-clip 1.0 \
  --seq-length 4096 --batched-circuits --batched-optimizer --circuit-batch-blocks 4 \
  --gpu 32 --dataset "$STAR_CODER"

python experiments.py --model gemma2 --adapter qpa --train openwebmath --train-mode cpt \
  --train-batch-size 192 --microbatch-size 6 --grad-clip 1.0 \
  --seq-length 4096 --batched-circuits --batched-optimizer --circuit-batch-blocks 4 \
  --gpu 32 --dataset "$OPEN_WEB_MATH"

python experiments.py --model gemma2 --adapter qpa --train magicoder-evol-instruct-110k --train-mode ift \
  --epochs 16 --train-batch-size 192 --microbatch-size 6 --grad-clip 1.0 \
  --seq-length 4096 --batched-circuits --batched-optimizer --circuit-batch-blocks 4 \
  --gpu 32 --dataset "$MAGICODER"

python experiments.py --model gemma2 --adapter qpa --train metamathqa --train-mode ift \
  --epochs 16 --train-batch-size 768 --microbatch-size 24 --grad-clip 1.0 \
  --seq-length 1024 --batched-circuits --batched-optimizer --circuit-batch-blocks 4 \
  --gpu 32 --dataset "$METAMATH"
```

### EQPA

```bash
python experiments.py --model gemma2 --adapter eqpa --train starcoder-python --train-mode cpt \
  --train-batch-size 192 --microbatch-size 6 --grad-clip 1.0 \
  --seq-length 4096 --batched-circuits --batched-optimizer --circuit-batch-blocks 4 \
  --gpu 32 --dataset "$STAR_CODER"

python experiments.py --model gemma2 --adapter eqpa --train openwebmath --train-mode cpt \
  --train-batch-size 192 --microbatch-size 6 --grad-clip 1.0 \
  --seq-length 4096 --batched-circuits --batched-optimizer --circuit-batch-blocks 4 \
  --gpu 32 --dataset "$OPEN_WEB_MATH"

python experiments.py --model gemma2 --adapter eqpa --train magicoder-evol-instruct-110k --train-mode ift \
  --epochs 16 --train-batch-size 192 --microbatch-size 6 --grad-clip 1.0 \
  --seq-length 4096 --batched-circuits --batched-optimizer --circuit-batch-blocks 4 \
  --gpu 32 --dataset "$MAGICODER"

python experiments.py --model gemma2 --adapter eqpa --train metamathqa --train-mode ift \
  --epochs 16 --train-batch-size 768 --microbatch-size 24 --grad-clip 1.0 \
  --seq-length 1024 --batched-circuits --batched-optimizer --circuit-batch-blocks 4 \
  --gpu 32 --dataset "$METAMATH"
```

## 五、逐 checkpoint 評估及續跑

`--run-dir` 指向含有 `run_config.json` 與 `checkpoints/` 的訓練目錄。本版 CPT 依累計的非 padding 輸入 tokens 每 1% 存檔，從 1% 到 100%，在達到各門檻的 optimizer update 完成後寫入 checkpoint。`--run-dir` 會依序評估這些里程碑中現有的 checkpoint，IFT 則逐 epoch 評估。評估的 GPU 張數可獨立於訓練設定。QPA／EQPA 使用 checkpoint 儲存的固定 A/B 作經典 LoRA 推論，避免每個生成步驟都重算量子電路。

| 用途 | Benchmark | 本版設定 |
| --- | --- | --- |
| 程式學習 | HumanEval | 164 題 Python 生成，0-shot，預設每題 50 個樣本，temperature 0.2、top-p 0.95，以單元測試計算 pass@1。 |
| 數學學習 | GSM8K | 測試集 1,319 題，5-shot，greedy 生成，比對最終答案。 |
| 遺忘指標 | HellaSwag | 選擇最合理的情境延續，validation，0-shot。 |
| 遺忘指標 | WinoGrande | 代名詞指涉與常識推理，validation，5-shot。 |
| 遺忘指標 | ARC-Challenge | 具挑戰性的科學選擇題，test，3-shot。 |

目前版的 `evaluate_benchmarks(..., baseline=True)` 會回傳空結果，因此逐 checkpoint 評估可取得各存檔的準確率，但 `forgetting` 可能為空。要計算掉點，先另外評估未掛 adapter 的 Gemma 2 2B，再用同一組 benchmark 設定計算 `base accuracy − checkpoint accuracy`。執行 base 評估時指定 `--model gemma2 --eval hellaswag winogrande arc-challenge --gpu 32`，需要時加上 `--model-path` 和 `--datasets-dir`。

HumanEval 需要可存取的 Docker Engine 及本機的 `python:3.9-slim` 映像。多節點評估時，每台參與評估的節點都要具備這兩項。在各節點執行 `docker pull python:3.9-slim` 與 `docker image inspect python:3.9-slim`。避免以 `sudo python` 執行訓練或評估，以免切換 Python 環境。若 NANO4 作業環境未提供 Docker daemon，可在有 Docker 的機器執行 HumanEval，並準備相同的 base checkpoint、資料與 run 目錄，將 `--gpu` 設成該次評估可用的 GPU 張數。其餘 benchmark 可獨立執行。[Docker Engine 安裝文件](https://docs.docker.com/engine/install/)

```bash
RUN_DIR="/實際路徑/runs/訓練結果目錄"

# 需要 Docker Engine，並先準備 python:3.9-slim
python experiments.py --eval humaneval --gpu 32 --run-dir "$RUN_DIR"

python experiments.py --eval gsm8k hellaswag winogrande arc-challenge --gpu 32 --run-dir "$RUN_DIR"
```

若 benchmark 目錄不在預設的 `~/Desktop/datasets`，請在上述指令加上 `--datasets-dir "/實際資料根目錄"`。若跨機器搬移後 base model 的原路徑失效，評估時可指定 `--model-path`。

Ctrl+C 會在目前安全的更新或評估邊界存檔。使用 `--resume` 時，程式從 checkpoint 恢復原本設定和訓練／評估進度。以下是 32 卡作業的續跑指令，跨節點時沿用第四節的啟動方式。續跑須使用 checkpoint 記錄的 GPU 張數，省略 `--gpu` 時會自動讀取該值。保留三支程式版本、模型及資料路徑，全量訓練與 smoke 的輸出目錄分開。

```bash
python experiments.py --gpu 32 --resume "$RUN_DIR/checkpoints/checkpoint_interrupted_training.pt"
python experiments.py --gpu 32 --resume "/實際路徑/評估輸出目錄/checkpoints/checkpoint_interrupted_evaluation.pt"
```
