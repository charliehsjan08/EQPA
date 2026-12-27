# bp_variance: barren plateaus (gradient variance) of QPA vs EQPA

## Why a new run
The existing data was not enough: `results\eqnn_tfim\grad_variance.csv` compares HEA vs shared EQNN on the TFIM (not the QPA/EQPA circuits),
and the training logs only record the quantum gradient **norm** per epoch (one init, one run), so the variance over random inits cannot be computed from them.

## What it does
`bp_variance.py`: the two circuits, **identical** to the training code (numpy statevector + adjoint gradient, verified against finite differences).
- QPA: |0>^n, L × [RY on all qubits → CNOT ladder], nL angles
- EQPA: |+>^n, L × [RZZ (open chain) → RX], (2n−1)L angles (v1 and v2 use the same circuit; the MLP sharing comes after the circuit and does not affect the circuit gradient)

Cost C(θ) = <ψ0|U†OU|ψ0>, θ ~ U[0,2π); we measure Var_θ[∂C/∂θ_k] (averaged over all k). Three observables:
- `zz`: O = Z0Z1 (local; inside the EQPA DLA so(2n)) → the standard BP test
- `rand`: O = D = Σ d_i|i><i|, d_i ~ N(0,1) (an "unstructured" model of the QPA effective observable, report Eq. effobs)
- `readout`: the authors' actual readout x_i = f(p_i) − mean f, f(p) = (0.6 tanh(0.1·2^(n−1) p))^0.15, C = Σ r_i x_i, r_i ~ N(0,1)

Scans: Var vs n (n = 2..14, with L = 2n and with the training value L = 8) and Var vs L (n = 10, L = 1..128), 500 random inits per point.

## Nano4 (account <NANO4_ACCOUNT>, partition 8gpus, 1 GPU, CPU only, about 30–45 minutes)
Upload (Windows cmd on the PC):
```
cd /d "<repo>\experiment"
scp -P 2222 -r bp_variance <NANO4_USER>@nano4.nchc.org.tw:~/work/
```
Nano4:
```
cd ~/work/bp_variance && sbatch job_bp.sbatch
```
Progress: `cd ~/work/bp_variance && tail -n 2 logs/*.log`
Download (PC):
```
cd /d "<repo>\experiment\bp_variance"
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/bp_variance/bp_results.tgz .
tar xzf bp_results.tgz
```
Plot (PC, inside experiment\bp_variance):
```
python plot_bp.py --csv-dir results --fig-dir ..\..\figures\bp_variance
```
→ `figures\bp_variance\bp_variance_vs_qubits.pdf` and `bp_variance_vs_L.pdf`; the slopes are written to `results\bp_slopes.txt`.

`preview\`: a local sanity check (n ≤ 10, 100 samples), for preview only; the report uses the Nano4 results.

`real_loss/`: the same QPA vs EQPA comparison, but for the gradient of the real GPT-2 training loss with respect to the circuit parameters (see `real_loss/README.md`). `real_loss/tools/plot_bp_loss.py` draws `bp_loss_vs_qubits.*`; running `plot_bp.py` with `--real-loss <path to bp_loss_results.csv>` adds it as panel (d) of `bp_variance_vs_qubits.*`.
