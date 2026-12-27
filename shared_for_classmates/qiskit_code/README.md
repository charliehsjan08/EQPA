# QPA / EQPA 的 Qiskit 實作（給組員寫報告用）

課程要求 quantum circuit 用 **Qiskit** 實作，並在 simulator 或 QPU 上執行。
這個資料夾是我們把 QPA / EQPA 的 parameter-generating circuit 從 TorchQuantum 換成 Qiskit 的程式碼，
加上說明、驗證結果和一個可以在筆電上幾秒跑完的 demo。

> 只有 **circuit 部分**換成 Qiskit。GPT-2、LoRA、mapping MLP、MLP sharing、learning rate、seed 等 classical 部分都和原本完全一樣。

---

## 1. 檔案

| 檔案 | 內容 |
|---|---|
| `src/qiskit_circuits.py` | **核心**。建 circuit（`QuantumCircuit` + `ParameterVector`）、在 Qiskit Aer 上執行、用 parameter-shift rule 算 gradient、接到 PyTorch。 |
| `src/eqpa_v2_qiskit_lora.py` | EQPA v2（E1 circuit + MLP sharing）訓練用的 model 檔。和原本 `eqpa_v2_lora.py` 只差 `QLayer` 這個 class。 |
| `src/qpa_qiskit_lora.py` | QPA（作者的 RY + CNOT circuit）訓練用的 model 檔。和作者的 `qpa_lora.py` 只差 `QLayer`。 |
| `demo.py` | 小 demo：畫 circuit、算 probability、檢查 Z2 symmetry、比較 parameter-shift 和 finite difference、用 shots 取樣。 |
| `tools/check_qiskit.py` | 和原本 TorchQuantum 版本逐項比對（需要 TorchQuantum 0.1.7，在 `reference_tq/`）。 |
| `tools/draw_qiskit_circuits.py` | 用 Qiskit 的 drawer 畫報告用的 circuit 圖。 |
| `figures/` | `qiskit_qpa_circuit.*`、`qiskit_eqpa_circuit.*`（png / pdf / txt），n = 4，一個 block。 |
| `results/` | `check_qiskit_log.txt` / `.json`（比對結果）、`demo_output.txt`（demo 輸出）。 |
| `reference_tq/` | 原本的 TorchQuantum 版本，只給比對用。 |

## 2. 兩個 circuit

n 個 qubit，同一個 block 重複 L 次（訓練時 L = 8）。

**QPA（Liu et al., ICLR 2025）**：從 |0⟩ⁿ 開始，每個 block = 每個 qubit 一個 RY(θ)，接著 CNOT ladder (0,1), (1,2), …, (n−2,n−1)。
每個 block 有 n 個 angle，總共 K = nL 個。

**EQPA（我們的 E1 ansatz）**：先用 H 把每個 qubit 變成 |+⟩，每個 block = open chain 上的 RZZ(θ)（n−1 個 bond，每個 angle 獨立），接著每個 qubit 一個 RX(θ)。
每個 block 有 2n−1 個 angle，總共 K = (2n−1)L 個。
每個 gate 都和 P = X^{⊗n} commute，|+⟩ⁿ 也是 P 的 eigenstate，所以 output 有 Z2 symmetry：**p_i = p_{2ⁿ−1−i}**（mirror pair 的機率一樣），這就是報告裡 mirror tie 的來源。

![EQPA circuit](figures/qiskit_eqpa_circuit.png)

兩個 circuit 的輸出都是 2ⁿ 個 computational-basis 機率 p_i，之後的 post-processing 和作者相同：
x_i = (0.6·tanh(0.1·2^{n−1}·p_i))^{0.15}，減掉平均後送進 mapping MLP，產生 LoRA 的權重。

## 3. 怎麼用 Qiskit 實作

### 3.1 建 circuit

```python
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

def build_circuit(ansatz, n, L):
    per_block = n if ansatz == 'RY_CNOT' else 2 * n - 1
    theta = ParameterVector('theta', L * per_block)   # 符號參數，之後再 bind 數值
    qc = QuantumCircuit(n)
    q = lambda w: n - 1 - w                           # 見 3.4 的 index convention
    k = 0
    if ansatz == 'E1':
        for w in range(n):
            qc.h(q(w))                                # |+>^n
    for _ in range(L):
        if ansatz == 'RY_CNOT':                       # QPA
            for w in range(n):
                qc.ry(theta[k], q(w)); k += 1
            for w in range(n - 1):
                qc.cx(q(w), q(w + 1))
        else:                                         # EQPA E1
            for w in range(n - 1):
                qc.rzz(theta[k], q(w), q(w + 1)); k += 1
            for w in range(n):
                qc.rx(theta[k], q(w)); k += 1
    qc.save_probabilities(label='probabilities')      # Aer 直接存下 2^n 個機率
    return qc, theta
```

### 3.2 在 Aer simulator 上執行

```python
from qiskit_aer import AerSimulator
backend = AerSimulator(method='statevector', precision='double')
binds = [{p: angles[:, k].tolist() for k, p in enumerate(theta)}]   # 一次 bind 很多組 angle
result = backend.run(qc, parameter_binds=binds).result()
probs = [result.data(j)['probabilities'] for j in range(len(angles))]
```

- 預設 **exact probabilities**（statevector，不取樣）。這就是我們訓練時用的設定。
- 設環境變數 `QISKIT_SHOTS=N`（N > 0）時，改成 `measure_all()` 加上 N 個 shots，用 counts / N 估計 p_i，就像在真的 QPU 上量測一樣。

### 3.3 Gradient：parameter-shift rule

訓練需要 ∂p_i/∂θ_k。RY、RX、RZZ 都是 exp(−iθG/2) 的形式，G 是 Pauli string（eigenvalue ±1），所以 parameter-shift rule 是**精確**的：

  ∂p_i/∂θ_k = [ p_i(θ + π/2·e_k) − p_i(θ − π/2·e_k) ] / 2

每個 training step 要多跑 2K 個 shifted circuit（例如 7 qubit 的 EQPA 是 K = 104，也就是 208 個 circuit），全部放在**同一個 Aer job** 裡一起跑。
我們把它包成 `torch.autograd.Function`，所以 PyTorch 的 `loss.backward()` 會自動呼叫：

```python
class _QiskitProbabilities(torch.autograd.Function):
    @staticmethod
    def forward(ctx, theta, runner):
        probs = runner.probabilities(theta.detach().double().cpu().numpy()[None])[0]
        ctx.runner = runner; ctx.save_for_backward(theta)
        return torch.as_tensor(probs, dtype=torch.float32, device=theta.device)

    @staticmethod
    def backward(ctx, grad_probs):
        (theta,) = ctx.saved_tensors
        base = theta.detach().double().cpu().numpy().ravel(); K = base.size
        shifts = np.tile(base, (2 * K, 1))
        shifts[np.arange(K), np.arange(K)] += np.pi / 2          # theta + pi/2 e_k
        shifts[K + np.arange(K), np.arange(K)] -= np.pi / 2      # theta - pi/2 e_k
        P = ctx.runner.probabilities(shifts)                     # 2K 個 circuit，一個 Aer job
        jacobian = 0.5 * (P[:K] - P[K:])                         # [K, 2^n]
        return torch.as_tensor(jacobian @ grad_probs.double().cpu().numpy(),
                               dtype=theta.dtype, device=theta.device), None
```

這和 TorchQuantum 的做法不一樣：TorchQuantum 是對 statevector 做 backpropagation（只在 simulator 上做得到）。
parameter-shift 只需要「跑 circuit、讀機率」，所以同一套程式在真的 QPU 上原則上也能用。

### 3.4 Index convention（容易出錯的地方）

TorchQuantum 的 wire 0 是 basis index 的**最高位**（big-endian），Qiskit 的 qubit 0 是**最低位**（little-endian）。
所以我們把 TorchQuantum 的 wire w 放到 Qiskit 的 qubit n−1−w，這樣 Qiskit 輸出的 p_i 和原本程式的 index 順序一樣，後面的 mapper 完全不用改。
（畫圖時用 `reverse_bits=True`，所以圖上最上面那條線是 wire 0。）

### 3.5 初始化

TorchQuantum 的每個 gate 各有一個 [1,1] 的參數，用 `uniform_(−π, π)` 初始化。我們用一樣的順序、一樣的呼叫方式產生 angle，
所以**同一個 seed 會得到完全相同的初始 angle**，後面 classical layer 的 random state 也相同，可以直接和舊的結果比。

## 4. 驗證結果

用和 NCHC Nano4 上相同的版本（qiskit 0.45.0、qiskit-aer 0.13.0、torch 2.5.1、torchquantum 0.1.7），在 CPU 上比對 Qiskit 和 TorchQuantum（`results/check_qiskit_log.txt`）：

| 比較項目 | QPA (n = 5–10) | EQPA E1 (n = 5–10) |
|---|---|---|
| 同 seed 初始 angle | 完全相同 | 完全相同 |
| max abs p_i 差異 | ≤ 7.5e-8 | ≤ 8.2e-8 |
| angle gradient 相對差 | ≤ 1.6e-6 | ≤ 1.7e-6 |
| Z2 symmetry max abs(p_i − p_{2ⁿ−1−i}) | （不對稱，正常） | 0（exact） |

完整的 EQPA v2 weight generator（circuit + sharing mapper，s = 0.5）：產生的 LoRA 權重相對差 2e-7，所有 trainable tensor 的 gradient 相對差 ≤ 2e-6（n_mlp 256 和 2048）。
這些差異都在 float32 的精度內（TorchQuantum 用 complex64，Aer 用 double）。

`demo.py`（4 qubits, L = 2）：parameter-shift 和 finite difference 的相對差約 3e-8；20000 shots 時 max abs(p_shots − p_exact) 約 4.5e-3，和 1/√shots ≈ 7e-3 同量級。
demo 在 qiskit 0.45 / aer 0.13 和 qiskit 2.6 / aer 0.18 都測過可以跑。

**速度**（4 個 CPU thread，一次 forward + backward）：7 qubits 約 0.06 s（和 TorchQuantum 差不多），10 qubits 約 0.17 s（TorchQuantum 是 0.07 s）。

**完整訓練（NCHC Nano4, H200, 2026-12-26/27）**：GPT-2 + WikiText-2，LoRA rank 4，L = 8，3 epochs，seed 2025，設定和原本完全相同，只把 circuit 換成 Qiskit Aer。

| run | qubits | Qiskit test PPL | TorchQuantum test PPL | 差異 |
|---|---|---|---|---|
| EQPA v2 (s = 0.5), n_mlp 2048 | 7 | 1.57876 | 1.57874 | +0.00002 |
| QPA, n_mlp 2048 | 7 | 1.58467 | 1.58506 | −0.00039 |
| EQPA v2 (s = 0.5), n_mlp 256 | 10 | 1.59452 | 1.59452 | 0.00000 |
| QPA, n_mlp 256 | 10 | 1.62399 | 1.62393 | +0.00006 |

四個 run 的差異都 ≤ 4e-4，比 EQPA 和 QPA 之間的差距（n_mlp 2048 約 0.006，n_mlp 256 約 0.029）小一個數量級以上。所以用 Qiskit 跑，主結果（EQPA 比 QPA 好）完全不變。
差異來自浮點誤差（complex64 vs double；parameter-shift 和 backprop 的 rounding 不同），經過 11 萬步 training 累積起來。

## 5. 怎麼跑

```
pip install qiskit qiskit-aer numpy torch
python demo.py                          # 4 qubits, L = 2，幾秒
python demo.py --qubits 7 --blocks 8    # 訓練時 GPT-2 n_mlp = 2048 的大小
python tools/draw_qiskit_circuits.py --qubits 4 --blocks 1 --out figures
```

在自己的程式裡用：

```python
import sys; sys.path.insert(0, 'src')
from qiskit_circuits import QiskitQLayer
layer = QiskitQLayer(n_blocks=8, n_qubits_=7, ansatz='E1')   # 或 ansatz='RY_CNOT'
p = layer.probabilities()          # torch tensor [2^n]，可以 backward
x = layer()                        # 作者的 post-processing 之後的 [2^n, 1]
```

`tools/check_qiskit.py` 需要 TorchQuantum 0.1.7 和舊版 qiskit 0.45（TorchQuantum 0.1.7 不支援 qiskit 1.x 以後的版本），只有想自己重做比對時才需要。

## 6. 報告可以這樣寫（參考，請用自己的話改寫）

> All quantum circuits are implemented in Qiskit. Each QPA and EQPA circuit is built as a parametrized `QuantumCircuit` (`ParameterVector` angles) and executed on the Qiskit Aer statevector simulator, which returns the 2ⁿ computational-basis probabilities p_i. Gradients with respect to the circuit angles are computed with the parameter-shift rule on the same simulator (2K shifted circuits per step for K angles). Against the TorchQuantum implementation used during development, with identical seeds, the initial angles are identical, the probabilities agree to below 1e-7, and the gradients to a relative error below 2e-6. Retraining QPA and EQPA on GPT-2 entirely with the Qiskit circuits (n_mlp = 2048 and 256) reproduces the TorchQuantum test perplexities to within 4e-4, an order of magnitude below the EQPA–QPA gap.

References：Qiskit（https://github.com/Qiskit/qiskit）、Qiskit Aer（https://github.com/Qiskit/qiskit-aer）；parameter-shift rule：Mitarai et al., PRA 98, 032309 (2018)；Schuld et al., PRA 99, 032331 (2019)。
