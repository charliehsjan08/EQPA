# Real-loss BP test (GPT-2, QPA vs EQPA v2)

This measures the variance of the gradient of the actual training loss with respect to the circuit parameters:
Var over random init of ∂L/∂θ_j (averaged over j), where L = GPT-2's cross-entropy on one fixed WikiText-2 batch (8 rows, seq 512).
Each draw rebuilds the whole hypernetwork (θ and the MLP are both redrawn with the training default init) and does one forward + backward pass; there is no training.

- The circuits / mappers are the training sources, unchanged: `qpa_src/qpa_lora.py` (QPA, RY+CNOT, |0>^n) and `qpa_src/eqpa_v2_lora.py` (EQPA v2, RZZ+RX, |+>^n, sharing s=0.5)
- L = 8, r = 4, n_mlp = 8192 … 16 → 5 … 14 qubits (for both mappers n = ceil(log2(ceil(204100/n_mlp))))
- 500 draws per point
- Deliberately different from training: fp32 (to avoid underflow of small gradients), dropout off (so the gradient depends only on the draw), and the GPT-2 body runs only once (the adapter is only on lm_head, so the hidden states do not depend on θ; the quick test checks that the loss matches the full model)
- Also records d_i = ∂L/∂p_i and e_i = ∂L/∂x_i (x = readout feature), to separate the circuit from the size of the gradient coming back from the classical part
- Main experiment `all`: θ and the MLP are both redrawn. Extra `theta`: the MLP is fixed (seed 0) and only θ is redrawn (takes almost no time, run together)

## 1. Upload (Windows cmd on the PC)

```
cd /d "<repo>\experiment\bp_variance"
scp -P 2222 -r real_loss <NANO4_USER>@nano4.nchc.org.tw:~/work/bp_variance/
```

## 2. Nano4 (after logging in with ssh)

```
cd ~/work/bp_variance/real_loss
bash setup.sh
Q=$(sbatch --parsable job_quick.sbatch); echo quick=$Q
sbatch --dependency=afterok:$Q job_bp_loss.sbatch
```

`setup.sh` only creates a `data` symlink to `~/work/eqpa_fig2/gpt2/data`; the environment is `~/work/eqpa_fig2/gpt2/.venv`, and nothing is downloaded.
The sbatch files default to `--account=<NANO4_ACCOUNT>`; if you get a wallet / credits error, use `sbatch --account=<NANO4_ACCOUNT> ...` instead.

Check progress:
```
squeue -u $USER
grep -E "check|CHECK|Projected|PASSED|Error" logs/slurm_quick_*.log
tail -n 3 logs/run_*.log
```

The quick test takes about 5 minutes; the full job runs 4 runs at the same time on 1 GPU, and the last line of the quick test prints a measured time estimate.

## 3. Download (Windows cmd on the PC)

```
cd /d "<repo>\experiment\bp_variance\real_loss"
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/bp_variance/real_loss/bp_loss_results.tgz .
```

Results: `outputs/figures/bp_loss_vs_qubits.png/.pdf`, `bp_loss_results.csv`, `bp_loss_slopes.txt`; all draws for each point are in `outputs/<method>_<redraw>/draws_*.npz`.
