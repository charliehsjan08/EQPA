# QPA／EQPA 更新：Temperature 與 Sharing

本說明對應本次的 `experiments.py` 與 `lora_models.py`。執行前請與原有的 `utility.py` 放在同一目錄。支援 Python 3.9；以下更新不修改量子電路或 LoRA rank。

## 1. 動機：處理 mirror tie，並更充分利用等變性

令量子位元數為 $N$、量測結果數為 $K=2^N$，索引 $i$ 的全位元互補索引為 $\bar i=K-1-i$。例如 $|001\rangle$ 與 $|110\rangle$ 為一組互補態。

EQPA 的 E1 電路使用 $|+\rangle^{\otimes N}$ 初態，且 RX、相鄰 RZZ 閘皆與全域位元翻轉 $X^{\otimes N}$ 對易，因此有

$$
p_i=p_{\bar i}.
$$

相同的量子機率可能使產生的權重區塊過度相似或受到鏡像關聯限制，也就是這裡討論的 **mirror tie**。不過，若 MLP 同時使用索引特徵，僅憑 $p_i=p_{\bar i}$ 並不能推論最終權重一定相同。

本次提供兩種處理方向：

- **Temperature：**在訓練機率中加入可調整的隨機擾動，放鬆每次取樣的鏡像相等限制，觀察是否能改善學習。
- **Sharing：**保留電路對稱性，把 MLP 分成共同的 even 部分與反號的 odd 部分；一組互補態只計算一個代表，再重建另一個輸出，並刪去 even／odd 之間的跨群連線。

兩者都是實驗設計，尚不能保證消除 mirror tie 或提升 PPL／benchmark 表現。原始 QPA 電路不保證具有上述互補對稱性，因此 sharing 僅用於 EQPA。

## 2. 參數與預設行為

| 參數 | 適用方法 | 預設值／範圍 | 作用 |
| --- | --- | --- | --- |
| `--temperature T` | QPA、EQPA | 預設 `0.0`；有限且 $T\geq0$ | 訓練時擾動完整量子機率分布 |
| `--sharing s` | EQPA | 新訓練預設 `1.0`；$0\leq s\leq1$ | 各 mapping layer 分配給 even 通道的比例 |

**兩個 CLI 選項互斥，不能同時指定；即使 `--temperature 0` 也不能與 `--sharing` 並用。**

對新的 EQPA 訓練：不指定兩者時使用 `sharing=1.0`；單獨指定 `--temperature` 時則使用原本的 dense mapper，停用 sharing。因此 **`--temperature 0` 是 dense EQPA 的無噪聲對照組，與完全不加這兩個選項不同**。舊 checkpoint 若沒有 sharing 設定，恢復時會保留原 dense mapper。

## 3. Temperature：以擾動放鬆鏡像限制

每次**訓練 forward**，對全部 $K$ 個量測結果重新抽取獨立的標準常態噪聲：

$$
\xi_i\overset{\mathrm{iid}}{\sim}\mathcal N(0,1),\qquad
a(T)=\frac{1}{1+T},\qquad
r_i(T)=\frac{\exp(a(T)\xi_i)}{\sum_{j=0}^{K-1}\exp(a(T)\xi_j)}.
$$

新的機率為

$$
\boxed{\tilde p_i=a(T)p_i+\bigl(1-a(T)\bigr)r_i(T).}
$$

這是兩個機率分布的凸組合，因此 $\tilde p_i\geq0$ 且 $\sum_i\tilde p_i=1$。當 $T=0$，程式直接保留原機率，**不抽噪聲**；當 $T\to\infty$，則 $\tilde p_i\to1/K=1/2^N$。

擾動發生在既有縮放、非線性處理、中心化與裁切之前。MLP 實際使用的量子特徵為

$$
h(x)=\left[0.60\tanh\!\left(0.1\cdot2^{N-1}x\right)\right]^{0.15},\qquad
q_i=h(\tilde p_i)-\frac1K\sum_j h(\tilde p_j).
$$

注意：$q_i$ 已經是中心化特徵，可以為負值，不再是正規化機率。

### 如何影響等變性與 mirror tie？

對原本 $p_i=p_{\bar i}$ 的 EQPA，有限且正的 $T$ 通常使單次取樣滿足

$$
\tilde p_i-\tilde p_{\bar i}
=\bigl(1-a(T)\bigr)\bigl(r_i(T)-r_{\bar i}(T)\bigr)\ne0.
$$

因此，原本相同的機率可暫時提供不同的 MLP 輸入。嚴格而言，這破壞的是**固定噪聲樣本下的互補機率相等關係**；電路本身沒有改變，且 iid 噪聲的分布仍對索引置換對稱，故兩者的期望機率仍相同。這不是替每個索引加入穩定、可學習的身分標記。

| 潛在好處 | 代價與限制 |
| --- | --- |
| 放鬆單次 forward 的鏡像相等限制，可能減輕 mirror tie | 偏離嚴格保留等變性的設計方向；隨機差異不保證轉化為可泛化的權重差異 |
| 類似噪聲正則化，可能改善過度依賴特定機率模式的情況 | 增加訓練隨機性與梯度變異，可能影響收斂與結果穩定性 |
| 不增加可訓練參數，也不修改量子電路 | 機率對原量子機率的直接梯度縮放為 $a(T)$；較大的 $T$ 會削弱量子訊號 |

**Temperature 並非越大越能打破 mirror tie。** 當 $T$ 過大，機率趨近均勻、所有 $q_i$ 趨近零，鏡像差異也重新消失；仍需比較不同設定的實驗結果。

### 評估時的行為

最新版只在訓練時抽 temperature 噪聲。Checkpoint 複製最近一次訓練 forward 實際使用的 A／B，包含該次噪聲的影響；存檔不會重跑生成器。評估載入這組固定矩陣，執行傳統 LoRA 計算，不再抽噪聲，也不會把矩陣中的既有噪聲影響消除。舊 checkpoint 若沒有固定 A／B，才以 eval 模式生成一次，此時不注入 temperature 噪聲。

## 4. Sharing：把 MLP 分成 even／odd 兩條路徑

### 輸入特徵與對稱性

令 $b_j\in\{-1,+1\}$ 為索引的帶符號位元（0 對應 −1，1 對應 +1）。程式以低位元先行的順序排列；互補索引滿足 $b_j(\bar i)=-b_j(i)$。Sharing 模式沒有 temperature 擾動，因此 $q_i=q_{\bar i}=q$。

每條分支各有 $N$ 個輸入：

$$
\mathbf u_i=[q,\ b_1b_2,\ b_2b_3,\ldots,\ b_{N-1}b_N],\qquad
\mathbf v_i=[qb_1,\ qb_2,\ldots,\ qb_N].
$$

全域位元翻轉時，$\mathbf u_{\bar i}=\mathbf u_i$，而 $\mathbf v_{\bar i}=-\mathbf v_i$。因此：

- **Even 分支 $E$：**接收共同特徵 $\mathbf u$，允許 bias；代表一組互補態的共同部分。
- **Odd 分支 $O$：**接收反號特徵 $\mathbf v$，所有 odd 線性層及 odd readout 都不使用 bias，以維持反號性。

目前附件的 mapper 由線性層組成，兩條分支沒有跨群連線，也沒有額外 activation。兩邊都使用量子特徵 $q$；$O$ 是學習後的輸出，不是直接令 $O=qb_j$。

例如程式中的 $|001\rangle$ 對應 $\mathbf b=(+1,-1,-1)$，而 $|110\rangle$ 對應 $(-1,+1,+1)$；兩者的 even 輸入都是 $[q,-1,+1]$，odd 輸入則互為相反數。

### 網路示意圖（$N=3$，$0<s<1$）

```mermaid
flowchart TD
    I["代表輸入 |001⟩：索引 i"]
    J["互補輸入 |110⟩：索引 ī"]
    I --> F["取 q 與帶符號位元 b；每組只送一個代表進 MLP"]
    J -. "q 相同、位元反號；不另跑 MLP" .-> F
    F --> U["even 輸入：q, b₁b₂, b₂b₃"]
    F --> V["odd 輸入：qb₁, qb₂, qb₃"]
    U --> E1(("e₁"))
    U --> E2(("e₂"))
    V --> O1(("o₁"))
    V --> O2(("o₂"))
    E1 --> EH["even 隱藏層：寬度 dₑ，可含 bias"]
    E2 --> EH
    O1 --> OH["odd 隱藏層：寬度 dₒ，不含 bias"]
    O2 --> OH
    EH --> E["共同特徵 readout：E"]
    OH --> O["反向特徵 readout：O"]
    E --> ZI["zᵢ = E + O"]
    O --> ZI
    E --> ZJ["z_ī = E − O"]
    O -- "反號" --> ZJ
```

圖中的圓點僅示意通道，實際各層通道數由 `sharing` 分配；ket 標記的是量測結果索引，不是更換量子電路初態。$z_i$ 是生成的**權重區塊**，不是機率或量子振幅；所有區塊會還原原索引順序，再裁切、整理成 LoRA 的 A／B。沒有減少量子位元數，也沒有修改量子電路。

### Sharing 控制的是通道比例，不是輸出權重

若一層總寬度為 $d$，則 even 寬度約為 $d_e=\operatorname{round}(sd)$，odd 寬度為 $d_o=d-d_e$；$0<s<1$ 時每群至少保留一個通道。各層總寬度維持原設定。

| `sharing` | 啟用分支 | 代表態與互補態的 readout |
| --- | --- | --- |
| `0.0` | 只有 odd | $z_i=O,\quad z_{\bar i}=-O$ |
| `1.0`（預設） | 只有 even | $z_i=z_{\bar i}=E$ |
| $0<s<1$ | even 與 odd | $z_i=E+O,\quad z_{\bar i}=E-O$ |

中間值**不是** $sE+(1-s)O$。當 $0<s<1$，輸出差異為 $z_i-z_{\bar i}=2O$；透過 odd 分支，可以在保留規定的等變關係下區分互補索引。**`sharing=1.0` 仍保留鏡像相同輸出，不能視為解除 mirror tie 的設定。**

Bias 只放在 even readout，可吸收進 $E$。純 odd 模式不使用 readout bias，且裁切後不再減去全域均值，以免額外加入 even 偏移；其他模式保留既有中心化流程。上表描述 readout 的配對關係，不能直接推論最終 $AB$ 也具有同樣形式。

### 優點、參數減少與資訊限制

| 潛在好處 | 代價與限制 |
| --- | --- |
| 使用 odd 部分表達鏡像差異，同時明確保留對稱變換規則 | `sharing=1` 沒有 odd 差異；`sharing=0` 則無法表達獨立的共同 even 部分 |
| 每組互補態只讓一個代表進 MLP，再以加減重建另一個輸出 | 必須依賴互補機率相等，不能直接套用於一般 QPA 或與 temperature 混用 |
| 刪除 even↔odd 跨群連線，可減少可訓練參數及對應梯度／optimizer state | 分支寬度與連線限制會縮小可表達的函數集合，可能損失任務所需資訊並降低表現 |
| 相鄰位元乘積編碼共同模式，$qb_j$ 提供量子條件下的反向特徵 | 純 even 模式失去區分兩個互補方向的能力；$q\approx0$ 時 odd 輸入也接近零 |

Even／odd 分解本身可逆：$E=(z_i+z_{\bar i})/2$、$O=(z_i-z_{\bar i})/2$；資訊限制來自分支取捨與目前的有限特徵、線性映射和通道配置，而不是加減重建公式本身。相鄰位元乘積可識別互補態的等價類，但目前線性 mapper 不等於任意的非線性特徵模型。

對相鄰的兩個內部 mapping layers，忽略 bias 與取整時，權重數約由 $dd'$ 變為

$$
d_e d'_e+d_o d'_o\approx\bigl[s^2+(1-s)^2\bigr]dd'.
$$

所以 `sharing=0.5` 對這些層約減少一半權重；**不代表整個 adapter 或 GPT-2／Gemma 2 的參數減半**。第一層輸入配置不同，最後的 chunk readout 仍保留原總寬度，量子電路也未縮小。

例如 GPT-2、rank 4、電路深度 8、chunk size 2048（$N=7$），依附件層寬計算、包含量子參數的可訓練 adapter 參數如下：

| EQPA mapper | 可訓練參數 | 相對原 dense EQPA 減少 |
| --- | ---: | ---: |
| 原 dense mapper | 106,312 | — |
| `sharing=0.0` | 103,752 | 2.41% |
| `sharing=0.5` | 87,096 | 18.08% |
| `sharing=1.0` | 106,280 | 0.03% |

這是參數量計算，不是速度或 PPL 的量測。代表態重用可能減少 MLP 計算，但量子模擬與凍結 backbone 的成本仍在；不保證整體訓練時間或記憶體使用量按相同比例下降。評估已使用固定 A／B，這兩個生成器機制不直接減少固定 LoRA 的推論計算。

## 5. 執行範例

先啟用原本可執行訓練的 Python 環境，並把以下路徑改為本機位置；也可把 `python` 換成 `"$QPA_PYTHON"`。

```bash
export GPT2_DIR="/path/to/GPT2"
export DATASETS_DIR="/path/to/datasets"
```

**Dense EQPA 對照組：無噪聲、無 sharing。**

```bash
python -u experiments.py --model gpt2 --model-path "$GPT2_DIR" \
  --datasets-dir "$DATASETS_DIR" --adapter eqpa \
  --train wikitext-2-raw-v1 --temperature 0.0
```

**EQPA temperature 實驗：保留相同 dense mapper，只改 $T$。**

```bash
python -u experiments.py --model gpt2 --model-path "$GPT2_DIR" \
  --datasets-dir "$DATASETS_DIR" --adapter eqpa \
  --train wikitext-2-raw-v1 --temperature 0.1
```

**QPA 也可使用 temperature：**

```bash
python -u experiments.py --model gpt2 --model-path "$GPT2_DIR" \
  --datasets-dir "$DATASETS_DIR" --adapter qpa \
  --train wikitext-2-raw-v1 --temperature 0.1
```

**EQPA sharing 實驗：同時保留 even／odd 通道。**

```bash
python -u experiments.py --model gpt2 --model-path "$GPT2_DIR" \
  --datasets-dir "$DATASETS_DIR" --adapter eqpa \
  --train wikitext-2-raw-v1 --sharing 0.5
```

將 `0.5` 改為 `0.0` 或 `1.0`，可比較純 odd 與純 even。若新 EQPA 訓練完全不加 `--sharing`、`--temperature`，等同使用 `--sharing 1.0`。

**Gemma 2 同樣支援；例如 CPT 搭配 sharing：**

```bash
python -u experiments.py --model gemma2 --model-path "/path/to/gemma-2-2b" \
  --datasets-dir "$DATASETS_DIR" --adapter eqpa \
  --train-mode cpt --train starcoder-python --sharing 0.5
```

上述 `0.1`、`0.5` 只是用法範例，不代表已驗證的最佳設定。初次檢查可在訓練指令後加上 `--smoke --warmup-steps 1 --measure-steps 2 --eval-steps 1`；正式比較時應固定資料、seed、rank、電路深度與 chunk size。

**評估既有 run 或恢復中斷：由儲存設定還原 temperature／sharing，不另指定新值。**

```bash
python -u experiments.py --datasets-dir "$DATASETS_DIR" \
  --eval arc-challenge --run-dir "/path/to/run"

python -u experiments.py \
  --resume "/path/to/run/checkpoints/checkpoint_interrupted_training.pt"
```

評估中斷時改用對應的 `checkpoint_interrupted_evaluation.pt`。Sharing 會改變 mapper 結構，不能在 resume／evaluation 時更換比例；要比較其他設定，請建立新的訓練 run。此處的 `--temperature` 是量子機率擾動參數，與文字生成採樣的 temperature 無關。
