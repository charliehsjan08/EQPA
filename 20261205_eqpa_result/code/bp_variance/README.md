# bp_variance：QPA vs EQPA 的 barren plateau（gradient variance）

## 為什麼要新跑
過去的資料不夠：`results\eqnn_tfim\grad_variance.csv` 是 TFIM 的 HEA vs shared EQNN（不是 QPA/EQPA 的 circuit），
訓練 log 只記每個 epoch 的 quantum gradient **norm**（一個 init、一個 run），算不出「對 random init 的 variance」。

## 做什麼
`bp_variance.py`：和訓練程式**完全相同**的兩個 circuit（numpy statevector + adjoint gradient，已用 finite difference 驗證）。
- QPA：|0>^n，L × [RY 全部 qubit → CNOT ladder]，nL 個角度
- EQPA：|+>^n，L × [RZZ (open chain) → RX]，(2n−1)L 個角度（v1、v2 的 circuit 一樣；MLP sharing 在 circuit 之後，不影響 circuit gradient）

Cost C(θ) = <ψ0|U†OU|ψ0>，θ ~ U[0,2π)，量 Var_θ[∂C/∂θ_k]（對所有 k 平均）。三種 observable：
- `zz`：O = Z0Z1（local；在 EQPA 的 DLA so(2n) 裡）→ 標準 BP 測試
- `rand`：O = D = Σ d_i|i><i|，d_i ~ N(0,1)（QPA effective observable 的「無結構」模型，report Eq. effobs）
- `readout`：作者真正的 readout x_i = f(p_i) − mean f，f(p) = (0.6 tanh(0.1·2^(n−1) p))^0.15，C = Σ r_i x_i，r_i ~ N(0,1)

掃描：Var vs n（n = 2..14，L = 2n 與訓練用的 L = 8）、Var vs L（n = 10，L = 1..128），每點 500 個 random init。

## Nano4（account <NANO4_ACCOUNT>、partition 8gpus、1 GPU、只用 CPU，約 30–45 分鐘）
上傳（PC 的 Windows cmd）：
```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment"
scp -P 2222 -r bp_variance <NANO4_USER>@nano4.nchc.org.tw:~/work/
```
Nano4：
```
cd ~/work/bp_variance && sbatch job_bp.sbatch
```
進度：`cd ~/work/bp_variance && tail -n 2 logs/*.log`
下載（PC）：
```
cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\bp_variance"
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/bp_variance/bp_results.tgz .
tar xzf bp_results.tgz
```
畫圖（PC，在 experiment\bp_variance 裡）：
```
python plot_bp.py --csv-dir results --fig-dir ..\..\figures\bp_variance
```
→ `figures\bp_variance\bp_variance_vs_qubits.pdf`、`bp_variance_vs_L.pdf`，slope 寫在 `results\bp_slopes.txt`。

`preview\`：在本機（n ≤ 10、100 samples）的 sanity check，只是預覽，report 用 Nano4 的結果。
