# EQPA 實驗結果總整理（2026-11-17 ～ 2026-11-26）

> **EQPA** = 作者的 QPA（Liu et al., ICLR 2025, arXiv:2410.09846；GitHub `CYLphysics/QPA` @ f98604f），只把 quantum circuit（ansatz）換成我們的 equivariant circuit **E1**，其他 classical 部分完全不動。
> 所有 training 都在 NCHC Nano4（H200）上執行。PPL 指 WikiText-2 的 test perplexity。
> 本文的主軸是 **loss-floor 假設**（第 7 節）。它解釋了 EQPA 什麼時候會失敗，而且已經被定量驗證。
> QPA 相對論文偏高約 0.015（第 8 節）：診斷 (b) 排除了 training 精度與 dropout；診斷 (c) 顯示主因是 learning rate，LR 1e-4 時 QPA 達到 1.4209。

---

## 0. 結論摘要

1. **E1 circuit 可以直接取代 QPA 的 RY+CNOT circuit**，PPL 相當，常常略勝：
   - GPT-2 的 6 個點中，EQPA 有 4 個比 QPA 好，差距都在 ±0.011 以內。
   - gemma-2-2b（論文實際使用的 model）的 6 個點，EQPA |+⟩ 和 |0⟩ 都和 QPA 相差 ≤ 0.002。
2. **在 gemma-2b 的 5、4 qubits，EQPA |+⟩ 曾經失敗**（+0.019、+0.035 PPL）。原因如下：
   - |+⟩ⁿ input 讓 probability 滿足鏡像對稱 p_i = p_{2ⁿ−1−i}（**mirror tie**），而 QPA 的 MLP 是 affine 的。
   - 所以某些 token pair 被迫共用同一個 LoRA row，每次 update 拿到相同的 Δlogit。
   - 當 base model 中 partner 的 logit 接近 target 的 logit 時，就產生一個**無法透過訓練消除的 loss floor**。
3. **Loss-floor 假設的定量驗證**：只用 base model 的 logit、完全不訓練，就預測出 PPL penalty：
   - gemma-2b 在 5、4 qubits 預測 +0.024、+0.043，實測 +0.019、+0.035；
   - 其他 6 個 Gemma 設定預測約 +0.001，實測約 0。
4. **Mirror tie 是必要條件，但不是充分條件**：
   - 改用 |0⟩ⁿ（沒有 tie）就完全修好；換 seed 也一樣失敗（floor 由 base model 決定，和 seed 無關）。
   - gemma-2-2b 的 tie 分佈和 gemma-2b 完全相同，但 partner 的 logit 低得多，所以沒有失敗。
5. **Model 選擇**：
   - 論文 Table 9 的 LoRA 參數數（r × 258,048）對應 hidden 2048（`gemma-2b`）。
   - 但只有 `gemma-2-2b` 能重現論文的 LoRA PPL：LoRA r4 是 1.4188，論文 1.418；gemma-2b 則是 1.4314。
   - 所以論文的參數表和實際使用的 model 不一致。
6. **QPA 相對論文偏高約 0.015**（GPT-2 和 Gemma 都有），LoRA 沒有這個偏差。原因是 **learning rate**：論文 Table 4 寫 LoRA 和 QPA 共用 LR 1e-5，但 QPA 在 1e-5 是 underfitting；LR 提高到 1e-4 後，gemma-2-2b 的 QPA n4096 從 1.4333 降到 1.4209，離論文的 1.417 只差 0.004。Training 精度與 dropout 的影響都 < 0.001。EQPA 和 QPA 一律在同一個 LR 下比較，所以 EQPA 的結論不受影響。
7. **EQPA v2（加上 MLP sharing，s=0.5，2026-11-26）在 GPT-2 上比 v1 和 QPA 都好**（第 12 節）：
   - 6 個點全部比 QPA 低，n256 低 0.029；和 v1 比，小 n 進步最多（n256 −0.018），n8192 持平（+0.001）。
   - 每個點的參數比 v1 少 19,216 個。n2048 只用 87,096 個參數就達到 1.5787，比 LoRA r4（204,100 個參數，1.5821）還低。
   - 單一 seed；sharing 帶進了 classical index feature，進步是否來自量子部分還需要 ablation。gemma-2-2b 還在跑。

---

## 1. 方法

### 1.1 QPA 怎麼產生 LoRA weights（作者原始碼 `qpa_lora.py`）

1. LoRA 只做在 `lm_head`。要產生的 weights 數 m = r(V + H)，V 是 vocab size，H 是 hidden size。
2. chunk 數 c = ⌈m / n_mlp⌉，qubit 數 n = ⌈log₂ c⌉。
3. Circuit 輸出 2ⁿ 個 probability p_i（exact statevector），經過 post-processing：
   x_i = (0.6·tanh(0.1·2ⁿ⁻¹·p_i))^0.15 − mean，只保留前 c 個。
4. 每個 x_i 和一組隨機 ±1 bit labels（**每次 forward 重新抽，不帶穩定資訊**）一起丟進 MappingModel MLP：(n+1)→32→64→128→128→64→32→32。
   - 這個 MLP **沒有 activation**，所以是 affine 的。
   - 接著 fc1 輸出 32→n_mlp，得到一個 chunk。
   - 因此 **chunk_i = u·x_i + v**（加上隨機 noise），所有 chunk 共用 u、v，只差一個純量 x_i。
5. 所有 chunk 接成 flat vector：
   - 前 V·r 個是 **A**（row-major，token t 用第 4t ～ 4t+3 個 weight，按 token id 排序）；
   - 後 r·H 個是 **B**；
   - α = 2r。

### 1.2 Circuit：QPA vs EQPA（E1）

| | QPA（作者） | EQPA E1（我們） |
|---|---|---|
| 初始態 | \|0⟩ⁿ | \|+⟩ⁿ（H layer）；另有 \|0⟩ⁿ 版本 |
| 每個 block（共 L = 8 個） | RY（每個 qubit）→ CNOT ladder (0,1)…(n−2,n−1) | RZZ（n−1 個 open-chain bond，獨立角度）→ RX（每個 qubit） |
| quantum parameters | n·L | (2n−1)·L |
| 對稱性 | 無 | 所有 gate 和 P = X⊗ⁿ commute（Z2-equivariant），DLA = so(2n) |

- 程式只改了 `class QLayer`，外加一行 import。|0⟩ⁿ 版本（`eqpa_zero_lora.py`）只差一行：`init_state = "zero"`。
- `tools/check_circuits.py` 驗證了以下幾點：
  - 和獨立的 numpy 模擬一致；
  - 每個角度都有 nonzero gradient；
  - |+⟩ⁿ 時 p_i = p_{2ⁿ−1−i}，|0⟩ⁿ 時對稱被打破；
  - QPA 參數數和論文 Table 8/9 一致。
- **參數數公式**（r = 4）：
  - QPA = 38,400 + 40n + 33·n_mlp；
  - EQPA = QPA + 8(n−1)；
  - LoRA = r(V + H)。
  - QPA 和 EQPA 的參數數和 H 無關。

### 1.3 Training 設定（論文 Table 4）

| | GPT-2 | Gemma |
|---|---|---|
| model | `gpt2`（V 50257、H 768） | `google/gemma-2b`（H 2048）、`google/gemma-2-2b`（H 2304），V 都是 256000 |
| epochs / dropout | 3 / 0.05 | 5 / 0.0 |
| 精度 | fp16 autocast | bf16 autocast |
| 共同設定 | LR 1e-5 linear decay、no warmup、batch 1、seq 512、seed 2025、L = 8、QPA/EQPA rank 4 | 同左 |
| padding | EOS padding，算進 loss（佔 test target 的 87.4%） | 同左（86.8%，left padding） |

作者的 GitHub 只有 GPT-2 script（而且其中的 train.py 有 NameError）。Gemma 部分是用 GPT-2 pipeline 做最小修改，所有修改都標記為 "GEMMA edit"。

---

## 2. 實驗一：GPT-2（Fig. 2 左圖），18 runs，2026-11-18

| n_mlp | qubits | QPA params | QPA | EQPA params | EQPA | EQPA − QPA |
|---|---|---|---|---|---|---|
| 256 | 10 | 47,248 | 1.6239 | 47,320 | **1.6126** | −0.0113 |
| 512 | 9 | 55,656 | **1.6017** | 55,720 | 1.6070 | +0.0053 |
| 1024 | 8 | 72,512 | **1.5888** | 72,568 | 1.5922 | +0.0034 |
| 2048 | 7 | 106,264 | 1.5851 | 106,312 | **1.5846** | −0.0005 |
| 4096 | 6 | 173,808 | 1.5771 | 173,848 | **1.5714** | −0.0057 |
| 8192 | 5 | 308,936 | 1.5702 | 308,968 | **1.5664** | −0.0038 |

| LoRA rank | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| params | 51,025 | 102,050 | 204,100 | 408,200 | 816,400 | 1,632,800 |
| PPL | 1.6037 | 1.5921 | 1.5821 | 1.5723 | 1.5604 | 1.5538 |

- 論文 Table 2：LoRA r4 是 1.595，QPA（106,264 params）是 1.583。我們是 1.5821 和 1.5851。
- 時間：LoRA 約 0.6 h/run，QPA 2.4 ～ 3.9 h，EQPA 2.9 ～ 4.8 h。EQPA 每次 update 慢約 1.2 ～ 1.3 倍。
- 圖：`results/figure2/fig2_gpt2_eqpa_v1.png`。

## 3. 實驗二：Gemma on `google/gemma-2b`，18 runs，2026-11-19（model 選錯）

| n_mlp | qubits | QPA | EQPA \|+⟩ | EQPA − QPA |
|---|---|---|---|---|
| 1024 | 10 | 1.4578 | **1.4555** | −0.0023 |
| 4096 | 8 | **1.4377** | 1.4394 | +0.0017 |
| 8192 | 7 | 1.4332 | **1.4302** | −0.0030 |
| 16258 | 6 | 1.4292 | **1.4285** | −0.0007 |
| 32768 | 5 | **1.4286** | 1.4475 | **+0.0189** |
| 65536 | 4 | **1.4287** | 1.4640 | **+0.0353** |

LoRA r1 到 r32：1.4484、1.4384、1.4314、1.4232、1.4163、1.4122。

兩個問題：
1. 整體比論文高 0.013 ～ 0.02；
2. EQPA 在 5、4 qubits 爆掉，而且 train loss 也比較高（0.3823 vs QPA 0.3564），是 underfitting。

## 4. 實驗三：驗證實驗 Q1–Q3（`fig2_gemma_check`），5 runs，2026-11-19

| | Run | 結果 | 對照 |
|---|---|---|---|
| Q1 | LoRA r4 on **gemma-2-2b** | **1.4188** | gemma-2b 1.4314；論文 1.418 |
| Q2 | EQPA **\|0⟩ⁿ** n16258 / n32768 / n65536（gemma-2b） | 1.4279 / **1.4286** / **1.4275** | \|+⟩ 1.4285 / 1.4475 / 1.4640；QPA 1.4292 / 1.4286 / 1.4287 |
| Q3 | EQPA \|+⟩ n65536，**seed 2026**（gemma-2b） | 1.4643 | seed 2025：1.4640（train loss 都是 0.3822） |

## 5. 實驗四：Gemma on `google/gemma-2-2b`，24 runs，2026-11-20

| n_mlp (qubits) | QPA | EQPA \|+⟩ | EQPA \|0⟩ |
|---|---|---|---|
| 1024 (10) | 1.4488 | **1.4467** | 1.4473 |
| 4096 (8) | 1.4333 | 1.4341 | **1.4329** |
| 8192 (7) | 1.4265 | **1.4260** | 1.4278 |
| 16258 (6) | 1.4265 | 1.4256 | **1.4250** |
| 32768 (5) | 1.4264 | 1.4269 | **1.4255** |
| 65536 (4) | 1.4241 | 1.4245 | **1.4236** |

LoRA r1 到 r32（params = r × 258,304）：1.4452、1.4291、1.4188、1.4139、1.4105、1.4082。

- **EQPA |+⟩ 在 5、4 qubits 沒有失敗**，雖然 tie 分佈和 gemma-2b 完全相同（見第 6 節）。
- LoRA r4 等於論文，但 QPA n4096（173,888 params）是 1.4333，論文是 1.417（見第 8 節）。

---

## 6. 分析 I：mirror tie 綁住了哪些 weights

### 6.1 機制

1. |+⟩ⁿ 是 X⊗ⁿ 的 eigenstate，E1 的所有 gate 又都和 X⊗ⁿ commute，所以 p_i = p_{2ⁿ−1−i}，也就是 x_i = x_{2ⁿ−1−i}。
2. 因為 chunk_i = u·x_i + v，**x 相同的兩個 chunk，在每個位置 j 的 weight 都相同**（只差隨機 bit-label noise）。
3. weight g = i·n_mlp + j 和 g′ = (2ⁿ−1−i)·n_mlp + j 綁在一起，條件是 2ⁿ−1−i < c 且 g′ < m。
4. A 按 token id 排列，所以 chunk 被綁，就等於 **token t 的 LoRA row 被迫等於 token t′ 的 row**。對所有 hidden state h 都有 Δlogit_t(h) = Δlogit_t′(h)。

### 6.2 計數公式

- tied chunk 數 T = max(0, 2c − 2ⁿ)，free chunk 數 F = 2ⁿ − c。
- EQPA 的 distinct 值數是 2ⁿ⁻¹，QPA 是 c。
- chunk 0 有 partner ⇔ c = 2ⁿ。

| 設定 | n | padding | 重複的 weights | 第一個被綁的 token id | 非 EOS target 落在被綁 row 的比例 |
|---|---|---|---|---|---|
| GPT-2，全部 n_mlp | 10 ～ 5 | 188 / 700 | 35.8% | 14,336 ～ 15,232 | 11.1% |
| Gemma 1024 / 4096 / 8192 | 10 / 8 / 7 | 0 | 49.2% | 6,144 | 41.2% |
| Gemma 16258 | 6 | 8,320 | 49.6% | 4,064（chunk 0 只綁到 B） | 45.9% |
| Gemma 32768 | 5 | 16,384 | 49.2% | **0** | **84.9%** |
| Gemma 65536 | 4 | 16,384 | 49.2% | **0** | **95.1%** |

- 重複 weights 的數量在每個 n 幾乎一樣，**不能**解釋為什麼只有 5、4 qubits 失敗。
- 真正的差別在**哪些 row 被綁**。在 5、4 qubits，chunk 0（token id 0 起，包含 special tokens 和最常見的字）被綁到最後一個 chunk（vocabulary 尾端的罕見字加上 B）。例如 n65536 時：EOS→聶（245761）、▁the→썼（246333）、▁.→霰（246714）。
- gemma-2b 和 gemma-2-2b 的 tie 分佈**完全相同**（V 相同，B 的大小差異不影響 partner）。
- 圖：`results/figure_tie/mirror_tie_map.png`、`eqpa_tie_explained.png`。

### 6.3 這一步還不夠

「常見字被綁到罕見字」只說明了 **tie 綁在哪裡**，沒有說明 **tie 造成多少傷害**。兩個反例：
1. GPT-2 的 EOS（87% 的 target）在每個 n 都和 'precision' 綁在一起，但 GPT-2 正常。
2. gemma-2-2b 的 tie 和 gemma-2b 完全相同，卻沒有失敗。

所以傷害大小必須由 base model 決定。這就是 loss-floor 假設。

---

## 7. 分析 II：loss-floor 假設（主要結論）

### 7.1 推導

- 在 target 是 t 的位置，令 base model 的 logit 為 l_t，partner 的 logit 為 l_t′，gap g = l_t − l_t′。
- Adapter 對 t 和 t′ 加上相同的 Δ，所以 t 和 t′ 之間的比例**永遠不變**：
  p(t) ≤ e^(l_t) / (e^(l_t) + e^(l_t′)) = 1 / (1 + e^(−g))。
- 所以這個位置的 loss 有一個無法消除的下限：

  **floor = log(1 + e^(l_t′ − l_t)) = softplus(−g)**

  沒有 partner 的位置 floor = 0。
- g 很大（partner 不可能出現）時 floor ≈ 0，tie 無害；g 小或為負時 floor 大，tie 有害。
- 對所有 test target 取平均，得到 nats/token 的 floor，再換算成 PPL penalty ≈ 1.43·(e^floor − 1)。
- 這是「row 完全共用、boost 無限大」時的上界估計（實際上 adapter 還能用其他方向去區分 t 和 t′，所以實測應該略小於預測）。

### 7.2 驗證（`fig2_gemma_check/tools/logit_gap.py`，base model，不訓練，1 GPU 約 15 分鐘）

| model | n_mlp | median gap g（被綁的非 EOS 位置） | g < 5 nats | floor（nats/token） | **預測 penalty** | **實測 EQPA\|+⟩ − QPA** |
|---|---|---|---|---|---|---|
| gemma-2b | 8192 | 21.3 | 1.8% | 0.00053 | +0.0008 | −0.0030 |
| gemma-2b | 16258 | 22.4 | 1.3% | 0.00047 | +0.0007 | −0.0007 |
| gemma-2b | 32768 | 26.6 | **2.6%** | **0.01634** | **+0.0236** | **+0.0189** |
| gemma-2b | 65536 | 23.6 | **2.3%** | **0.02947** | **+0.0428** | **+0.0353** |
| gemma-2-2b | 8192 | 25.0 | 1.4% | 0.00089 | +0.0013 | −0.0005 |
| gemma-2-2b | 16258 | 25.7 | 1.3% | 0.00098 | +0.0014 | −0.0009 |
| gemma-2-2b | 32768 | 29.2 | 0.8% | 0.00096 | +0.0014 | +0.0005 |
| gemma-2-2b | 65536 | 26.9 | 0.7% | 0.00099 | +0.0014 | +0.0004 |

**結果**：
1. 8 個設定中，預測正確分出了 2 個失敗和 6 個正常。失敗的兩點，預測值和實測值相差 20% 以內，而且如預期略大於實測。
2. **EOS 不是原因**：EOS 部分的 floor 在所有設定都是 0。
3. **最常見的字也不是原因**：the、","、"."、of、and、to、in 和各自 partner 的 median gap 都有 21 ～ 38 nats，floor ≈ 0。
4. 傷害來自**少數 gap 很小的 pair**。在 gemma-2b 的 5、4 qubits，g < 5 的位置佔 2.3 ～ 2.6%；gemma-2-2b 只有 0.7 ～ 0.8%，而且 gap 更大。也就是說，gemma-2b 給某些尾端 partner 偏高的 logit，讓它們成為真正的競爭者。

### 7.3 一個機制解釋所有觀察

| 觀察 | 解釋 |
|---|---|
| gemma-2b 只在 5、4 qubits 失敗 | 只有這兩個設定把低 id 區塊綁到 vocabulary 尾端，產生大量小 gap 的 pair |
| 改成 \|0⟩ⁿ 就修好 | 沒有 mirror tie，floor = 0 |
| 換 seed 沒用，train loss 也一樣 | floor 只由 base model 的 logit 決定，和初始化無關 |
| 失敗時 train loss 也升高 | floor 是 loss 的下限，train 和 test 都受影響（underfitting） |
| gemma-2-2b 沒有失敗 | tie 相同，但 partner 的 logit 低很多，floor ≈ 0.001 |
| 6 qubits 以上、GPT-2 都沒事 | 低 id 沒被綁到尾端，floor ≈ 0.001 或更小 |

### 7.4 限制

- 預測是上界估計。實際 adapter 是 rank 4 而且有 bit-label noise，所以實測略小於預測，符合觀察。
- 還沒列出到底是哪幾組 pair 貢獻了大部分的 floor。

---

## 8. QPA 相對論文偏高：主因是 learning rate

| | 論文 LoRA r4 | 我們 LoRA r4 | 論文 QPA | 我們 QPA | 論文 QPA − LoRA | 我們 QPA − LoRA |
|---|---|---|---|---|---|---|
| GPT-2（106,264） | 1.595 | 1.5821 | 1.583 | 1.5851 | −0.012 | **+0.003** |
| Gemma-2（173,888） | 1.418 | 1.4188 | 1.417 | 1.4333 | −0.001 | **+0.0145** |

兩個 model 上，QPA 相對 LoRA 都比論文差了大約 0.015，所以是 **QPA 專屬**的差異。

### 8.1 診斷 (b)：gemma-2-2b，QPA n4096，2026-11-20

| 設定 | ep1 | ep2 | ep3 | ep4 | ep5 test PPL | ep5 train loss | Δ vs 基準 |
|---|---|---|---|---|---|---|---|
| bf16, dropout 0.0（panel 基準） | 1.4603 | 1.4386 | 1.4348 | 1.4336 | 1.4333 | 0.3611 | — |
| fp32, dropout 0.0 | 1.4598 | 1.4383 | 1.4347 | 1.4337 | 1.4332 | 0.3609 | −0.0001 |
| bf16, dropout 0.05 | 1.4541 | 1.4368 | 1.4338 | 1.4332 | 1.4327 | 0.3616 | −0.0006 |
| fp32, dropout 0.05 | 1.4541 | 1.4363 | 1.4338 | 1.4331 | 1.4326 | 0.3614 | −0.0007 |
| LoRA r4（參考） | 1.4338 | 1.4236 | 1.4202 | 1.4191 | 1.4188 | 0.3484 | −0.0145 |

解讀：

1. **Training 精度不是原因**：fp32 和 bf16 只差 0.0001，在 noise 範圍內。
2. **Dropout 不是主因**：0.05 只改善 0.0006，主要在第 1 個 epoch（1.4603 → 1.4541），到第 5 個 epoch 幾乎收斂到同一點。兩者合計 0.0007，距離論文的 1.417 還差約 0.016。
3. **QPA 是 underfitting**：QPA 的 train loss（0.361）比 LoRA（0.348）高約 0.013 nats，和 test loss 的差距（ln 1.4333 − ln 1.4188 ≈ 0.010）大小相當。也就是說，QPA 在 training set 上就比 LoRA 擬合得差，不是 generalization 的問題。
4. **作者公開的 code 沒有線索**：`QPA_authors_original/train.py` 的 learning rate 也是 1e-5、linear decay、無 warmup，和我們一致；但這個檔案本身有 NameError（`QTLoRALayer` 未定義），因此論文數字實際使用的 script 和設定無法確認。
5. 剩下的可能（皆未驗證）：論文 QPA 用了不同的 learning rate 或更多 epoch；或回報的是最佳 checkpoint、不同的評估方式。因為 LoRA 能重現到 0.001 以內，評估方式不同的可能性較低。

### 8.2 診斷 (c)：learning rate，gemma-2-2b，QPA n4096，bf16，dropout 0.0，2026-11-21

| LR | ep1 | ep2 | ep3 | ep4 | ep5 test PPL | ep5 train loss | Δ vs 1e-5 |
|---|---|---|---|---|---|---|---|
| 1e-5（panel，論文 Table 4） | 1.4603 | 1.4386 | 1.4348 | 1.4336 | 1.4333 | 0.3611 | — |
| 3e-5 | 1.4346 | 1.4299 | 1.4284 | 1.4276 | 1.4273 | 0.3568 | −0.0060 |
| 1e-4 | 1.4281 | 1.4255 | 1.4228 | 1.4216 | **1.4209** | 0.3523 | −0.0124 |
| 3e-4 | 1.4263 | 1.4247 | 1.4226 | 1.4216 | **1.4205** | 0.3522 | −0.0128 |
| LoRA r4，1e-5（參考） | 1.4338 | 1.4236 | 1.4202 | 1.4191 | 1.4188 | 0.3484 | |
| 論文 QPA（173,888） | | | | | 1.417 | | |

解讀：

1. **LR 是主因**：LR 從 1e-5 提高到 1e-4，test PPL 改善 0.0124，train loss 也從 0.361 降到 0.352，接近 LoRA 的 0.348。第 8.1 節看到的 underfitting 大部分消失。
2. **1e-4 到 3e-4 已經飽和**（1.4209 → 1.4205），而且 3e-4 沒有發散。
3. **和論文的差距**：從 0.016 縮小到 **0.0035**（1.4205 vs 1.417）；和我們的 LoRA 只差 0.0017。剩下的部分可能來自 seed、epoch 數或其他未公開的細節，在這個量級已不易區分。
4. **推論**：論文 Table 4 寫 LoRA 與 QPA 共用 LR 1e-5，但 QPA 在 1e-5 明顯沒有收斂。論文的 QPA 數字很可能是用較大的 LR（或其他未寫明的設定）跑出來的。這是推論，無法從公開的 code 證實；我們依規定不聯絡作者。
5. **限制**：我們沒有在較大的 LR 下重跑 LoRA。LoRA 在 1e-5 已重現論文（1.4188 vs 1.418），所以論文的 LoRA 應該就是用 1e-5。

**對本專案的影響**：EQPA 的所有結論都是和**我們自己在同一 pipeline、同一 LR（1e-5）下跑的 QPA** 比較，所以 EQPA vs QPA 的結論成立。但兩者在 1e-5 都受 LR 限制，所以報告中的絕對 PPL 應註明「LR 1e-5，依論文 Table 4」。若要確認 EQPA 在調好的 LR 下仍和 QPA 相當，可以補跑 EQPA n4096 在 LR 1e-4 的點（見第 10 節）。
---

## 9. 對報告的意義

1. **E1（Z2-equivariant，DLA so(2n)）作為 QPA 的 circuit 是可行的**。參數只多 8(n−1) 個（佔總參數 < 0.1%），PPL 和 QPA 相當，常常略好。
2. **|+⟩ⁿ input 的 trade-off**：
   - |+⟩ⁿ 保持 input 對稱，這是 EQNN 的初衷，也和 trainability 有關。
   - 但在 QPA「按位置分配 weights」加上 affine MLP 的架構裡，對稱性會變成 **weight sharing（mirror tie）**。
   - 它是否有害，可以事先用 base model 的 logit 算出 loss floor 來預測，不用先訓練。
   - |0⟩ⁿ 保留 equivariant gates、打破 input 對稱，在所有設定都沒有問題。
3. **這個發現的通用意義**：quantum circuit 的對稱性會透過 classical post-processing 傳到生成的 weights 上。設計 symmetric ansatz 時，要檢查對稱性映射到參數空間後綁住了什麼。
4. **論文的不一致**：Gemma 的參數表（hidden 2048）和能重現 PPL 的 model（gemma-2-2b，hidden 2304）不符。

## 10. 下一步

- （可選）診斷 (d)：EQPA |+⟩ 與 |0⟩ 的 n4096 在 LR 1e-4 各跑一次（gemma-2-2b），確認在調好的 LR 下 EQPA 仍和 QPA（1.4209）相當。
- （可選）列出貢獻最多 floor 的 token pair。
- （可選）一個不改 classical 部分的 |+⟩ 修正：選擇 n_mlp 時避開 c = 2ⁿ，或讓 mirror pair 落在 B 或 padding。

---

## 11. 檔案位置（`final project\EQPA\`，2026-11-25 起請用 README 的舊→新路徑表換算）

| 內容 | 位置 |
|---|---|
| 作者原始碼（不改動） | `QPA_authors_original\` |
| Circuit 說明與比較圖 | `ANSATZ_WALKTHROUGH.md`、`qpa_vs_eqpa_circuit.png` |
| GPT-2 package 與結果 | `eqpa_fig2\gpt2\` |
| Gemma（gemma-2b）package 與結果 | `eqpa_fig2\gemma\` |
| Gemma（gemma-2-2b）package 與結果 | `eqpa_fig2\gemma-2-2b\`（`results\gemma2_results.tgz`） |
| Fig. 2 圖與 CSV | `results\figure2\`（命名 `fig2_<model>_eqpa_<version>.png/.pdf`、`fig2_<model>_results_<version>.csv`；model = gpt2、gemma-2b、gemma-2-2b） |
| Mirror tie / loss floor 圖 | `results\figure_tie\` |
| 驗證實驗與分析工具 | `fig2_gemma_check\`（`tie_analysis.py`、`logit_gap.py`、`compare.py`、`plot_tie_*.py`） |
| 簡報 | `..\slides\EQPA_results.pptx` |
| EQPA v2（MLP sharing）package 與結果 | `experiment\eqpa\eqpa_v2\`（GPT-2 結果：`gpt2\results\gpt2_eqpa_v2_results.tgz`）；Fig. 2 圖：`results\figure2\fig2_gpt2_eqpa_v2.*`、`fig2_gpt2_results_v2.csv` |

---

## 12. 實驗五：EQPA v2（MLP sharing），GPT-2，6 runs，2026-11-26

**改了什麼**：v1 的 circuit 完全不變（E1，|+⟩ⁿ），只把 hypernetwork 的 mapping MLP 換成同學 Ian 的 **MLP sharing** 版本（s = 0.5，不使用 temperature）。細節見 `research_note\MLP_sharing_explained.md`。
- 每個 basis index 用固定的 signed bits b_j 當 classical feature：even 分支吃 [q, b_j b_{j+1}]，odd 分支吃 q·b_j。
- 每個 mirror pair (i, ī) 只算一次，z_i = E + O、z_ī = E − O，所以 **mirror tie 被打破**（s = 1 時 O = 0，又回到 tie，所以不用 s = 1）。
- Training 設定和 v1 完全相同（LR 1e-5、3 epochs、dropout 0.05、batch 1、seq 512、seed 2025）；LoRA 和 QPA 沿用第 2 節的結果，沒有重跑。
- Package：`experiment\eqpa\eqpa_v2\gpt2\`；Nano4 job 858355（quick）、858356（pack，6 runs 共用 1 張 H200）。

| n_mlp | qubits | 參數 v1 → v2 | EQPA v1 | **EQPA v2** | QPA | v2 − v1 | v2 − QPA |
|---|---|---|---|---|---|---|---|
| 256 | 10 | 47,320 → 28,104 | 1.6126 | **1.5945** | 1.6239 | −0.0181 | −0.0294 |
| 512 | 9 | 55,720 → 36,504 | 1.6070 | **1.5892** | 1.6017 | −0.0178 | −0.0125 |
| 1024 | 8 | 72,568 → 53,352 | 1.5922 | **1.5846** | 1.5888 | −0.0077 | −0.0042 |
| 2048 | 7 | 106,312 → 87,096 | 1.5846 | **1.5787** | 1.5851 | −0.0059 | −0.0063 |
| 4096 | 6 | 173,848 → 154,632 | 1.5714 | **1.5701** | 1.5771 | −0.0013 | −0.0070 |
| 8192 | 5 | 308,968 → 289,752 | 1.5664 | 1.5676 | 1.5702 | +0.0012 | −0.0026 |

LoRA 對照：r1 1.6037（51,025）、r2 1.5921（102,050）、r4 1.5821（204,100）、r8 1.5723（408,200）。

**觀察**
1. v2 在 6 個點都比 QPA 好，而且參數更少，整條曲線往左下移（圖：`results\figure2\fig2_gpt2_eqpa_v2.png`）。
2. 進步集中在小 n_mlp（多 qubits、每個 chunk 小）的區域；n_mlp ≥ 4096 時和 v1 幾乎一樣。
3. 參數少 19,216 個全部來自 mapping MLP（block-diagonal）；最大的 `fc1`（32 × n_mlp）沒變。
4. **Training 時間比 v1 長約 25%**（n256：6.03 h vs 4.83 h；n8192：3.69 h vs 2.90 h；兩者都是 6 runs 共用 1 張 GPU）。參數少不代表快：時間主要花在 GPT-2 本身的 forward/backward，sharing 把 MLP 拆成兩個分支、增加很多小 op。Ian 量到的 n2048 也是 EQPA 12,308 s vs QPA 10,587 s。

**限制與下一步**
- 單一 seed（2025）。差距 0.001–0.006 的點需要多個 seed 才能下結論。
- **Confound**：sharing 讓 MLP 直接拿到 classical index feature b_j，centered rank 從 dense 的 1 變成 2N。進步可能來自這些 classical feature，不是量子 circuit。需要做 **q 設成常數的 ablation**（保留 index feature、拿掉 quantum input）。
- gemma-2-2b 的 6 runs 正在 Nano4 上跑（第一次 quick test 因為 GPU float32 下 |p_i − p_ī| = 1.6e-6 超過 1e-6 的檢查門檻而停下，門檻已放寬到 1e-5 後重送）。結果出來後補在本節。

## 13. 各 run 耗時（Nano4，H200）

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

**gemma-2b，LoRA / QPA / EQPA v1**：3 個 Slurm job，每個 job 2 張 H200、6 個 run，每張 GPU 同時 3 個 run。2026-11-19。

| run | epochs | train (h:mm) | eval (h:mm) | train + eval (h:mm) | median s/update |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lora_r1` | 5 | 1:50 | 0:33 | 2:22 | 0.035 |
| `lora_r2` | 5 | 1:54 | 0:34 | 2:28 | 0.037 |
| `lora_r4` | 5 | 1:58 | 0:35 | 2:33 | 0.037 |
| `lora_r8` | 5 | 2:03 | 0:36 | 2:39 | 0.038 |
| `lora_r16` | 5 | 2:09 | 0:37 | 2:46 | 0.040 |
| `lora_r32` | 5 | 2:14 | 0:39 | 2:53 | 0.041 |
| `qpa_n1024` | 5 | 6:58 | 0:38 | 7:36 | 0.106 |
| `qpa_n4096` | 5 | 6:08 | 0:43 | 6:51 | 0.094 |
| `qpa_n8192` | 5 | 5:58 | 0:44 | 6:42 | 0.093 |
| `qpa_n16258` | 5 | 5:37 | 0:42 | 6:20 | 0.085 |
| `qpa_n32768` | 5 | 5:20 | 0:40 | 6:00 | 0.078 |
| `qpa_n65536` | 5 | 5:03 | 0:40 | 5:43 | 0.076 |
| `eqpa_n1024` | 5 | 8:51 | 0:33 | 9:24 | 0.159 |
| `eqpa_n4096` | 5 | 7:37 | 0:33 | 8:10 | 0.129 |
| `eqpa_n8192` | 5 | 7:07 | 0:39 | 7:46 | 0.118 |
| `eqpa_n16258` | 5 | 6:31 | 0:42 | 7:13 | 0.105 |
| `eqpa_n32768` | 5 | 6:03 | 0:40 | 6:43 | 0.093 |
| `eqpa_n65536` | 5 | 5:27 | 0:40 | 6:07 | 0.079 |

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

`fig2_gemma_check`（第 4、8 節）的 run 結果沒有帶回本機，所以耗時未知。gemma-2-2b 的 EQPA v2 還在跑。
