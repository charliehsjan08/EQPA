# Qiskit port — Qiskit version of the main result (Fig. 2, GPT-2): Nano4 steps

## What this package does

The course requires the quantum circuits to be implemented in **Qiskit** and run on a simulator or a QPU. The original training code uses TorchQuantum.
This package **replaces the circuit part with Qiskit** and leaves every classical part (GPT-2, LoRA, mapper, sharing, learning rate, seed, …) unchanged.

| File | Contents |
|---|---|
| `qpa_src/qiskit_circuits.py` | New. Builds the circuits with `QuantumCircuit` + `ParameterVector`, runs them on **Qiskit Aer** (`AerSimulator`, statevector, double), and outputs the 2^n probabilities. Gradients use the **parameter-shift rule** (also running the 2K shifted circuits on Aer). |
| `qpa_src/eqpa_v2_qiskit_lora.py` | = `eqpa_v2_lora.py` with only `QLayer` replaced by the Qiskit E1 circuit (\|+⟩ⁿ, L × [RZZ chain → RX]). |
| `qpa_src/qpa_qiskit_lora.py` | = the authors' `qpa_lora.py` with only `QLayer` replaced by the Qiskit RY+CNOT circuit (\|0⟩ⁿ). |
| `reference_tq/` | The original TorchQuantum versions, used only for comparison by `tools/check_qiskit.py`. |
| `tools/check_qiskit.py` | Qiskit vs TorchQuantum: initial angles, probabilities, gradients, and the whole generator. |
| `tools/compare_tq.py` | After (or during) the runs, compares Qiskit's test PPL with the earlier TorchQuantum PPL at the same epoch. |
| `tools/draw_qiskit_circuits.py` | Draws the circuits with Qiskit's own drawer (`figures/`). |

Checked in the cloud with **the same versions as Nano4** (qiskit 0.45.0, qiskit-aer 0.13.0, torch 2.5.1, torchquantum 0.1.7):
QPA and EQPA, n = 5…10, all OK. With the same seed the initial angles are identical, max|Δp| ≤ 8e-8, and the relative gradient difference is ≤ 2e-6
(the difference comes from TorchQuantum using complex64). The relative difference of the full EQPA v2 generator output is 2e-7. Logs are in `results/local_check/`.

`sweep.tsv` (same seed and settings, so in theory it should reproduce the earlier PPL, with differences only from floating-point error):

| row | method | n_mlp | qubits | earlier TorchQuantum 3-epoch PPL |
|---|---|---|---|---|
| 0 | EQPA v2 s=0.5 | 2048 | 7 | 1.57874 |
| 1 | QPA | 2048 | 7 | 1.58506 |
| 2 | EQPA v2 s=0.5 | 256 | 10 | 1.59452 |
| 3 | QPA | 256 | 10 | 1.62393 |

## 1. Upload (Windows cmd on the PC)

```
cd /d "<repo>\experiment"
scp -P 2222 -r qiskit_port <NANO4_USER>@nano4.nchc.org.tw:~/work/
```

## 2. On Nano4 (after logging in with ssh)

```
cd ~/work/qiskit_port/gpt2
bash setup.sh
Q=$(sbatch --parsable job_quick.sbatch); echo quick=$Q
sbatch --dependency=afterok:$Q job_pack.sbatch 0 2
sbatch --dependency=afterok:$Q job_pack.sbatch 1 3
```

`setup.sh` only creates two symlinks, `.venv` and `data`, pointing to `~/work/eqpa_fig2/gpt2` (the v1 environment already has Qiskit 0.45 + Aer 0.13); nothing is downloaded.
If sbatch says the wallet has 0 credits, resubmit with `--account=<NANO4_ACCOUNT>`.

The quick test (about 15–30 minutes) first runs `check_qiskit.py`, `check_v2.py`, 4 smoke runs and a resume test, then prints a `QUICK TEST REPORT` (including the projected hours for each run).
The full runs are split into two jobs (each with 1 GPU, 12 CPUs, which is the Nano4 limit, and 2 runs): `sbatch job_pack.sbatch 0 2` and `sbatch job_pack.sbatch 1 3`.

Check progress:
```
squeue -u $USER
grep "check_qiskit\|-> OK\|-> FAIL" logs/slurm_quick_*.log | tail -20
grep -A30 "QUICK TEST REPORT" logs/slurm_quick_*.log
for f in logs/task_*.log; do echo "$f: $(grep -o 'Epoch [0-9]/3.\{0,40\}' $f | tail -1)"; done
python3 tools/compare_tq.py
```

## 3. When done (Nano4)

```
cd ~/work/qiskit_port/gpt2
python3 tools/compare_tq.py
tar czf qiskit_port_results.tgz outputs/check_qiskit.json outputs/qiskit_vs_torchquantum.csv outputs/qiskit_*/summary.json outputs/qiskit_*/run_config.json outputs/qiskit_*/epoch_metrics.json outputs/quick/quick_report.json logs
```

## 4. Download (Windows cmd on the PC)

```
cd /d "<repo>\experiment\qiskit_port\gpt2"
scp -P 2222 <NANO4_USER>@nano4.nchc.org.tw:~/work/qiskit_port/gpt2/qiskit_port_results.tgz results\
```
