# EQPA: Equivariant Quantum Parameter Adaptation

<<<<<<< HEAD
This repository contains the **code and experimental results** of our final project for *Introduction to Quantum Information and Computation*. It is meant to let others re-run the experiments and reproduce the numbers and figures in our report.
The report, notes and paper PDFs are not included.

**EQPA** takes QPA (a parameter-efficient fine-tuning method that uses a parameterized quantum circuit to generate LoRA weights) and replaces its circuit with a symmetry-respecting E1 ansatz (initial state |+⟩ⁿ, L × [RZZ chain → RX]), combined with an MLP sharing mapper.
Experiments fine-tune **GPT-2** and **Gemma-2-2B / gemma-2b** on **WikiText-2**; the metric is test perplexity (PPL).
=======
**EQPA** 是把 QPA（用 parameterized quantum circuit 產生 LoRA 權重的 parameter-efficient fine-tuning 方法）的 circuit 換成具有對稱性的 E1 ansatz（|+⟩ⁿ 初始態，L × [RZZ chain → RX]），再加上 MLP sharing mapper。
實驗在 **GPT-2** 和 **Gemma-2-2B / gemma-2b** 上用 **WikiText-2** 做 fine-tuning，指標是 test perplexity（PPL）。
>>>>>>> origin/main

## Repository layout

| Path | Contents |
| --- | --- |
| `experiment/eqpa_fig2/v1/{gpt2, gemma, gemma-2-2b}/` | EQPA v1 (no sharing), QPA and the LoRA baseline. **`v1/gpt2` is where the environment is built** (`setup.sh`, `requirements.txt`, `get_data.sh`). |
| `experiment/eqpa_fig2/v2_sharing/{gpt2, gemma-2-2b}/` | EQPA (MLP sharing, s = 0.5): the main result of the report. |
| `experiment/eqpa_test/` | Sweeps and ablations: `sharing_sweep/`, `rank_sweep/`, `L_sweep/`, `lr_warmup+cosine/`, `s_probe/`, `qpa_sharing/`. |
| `experiment/qiskit_port/gpt2/` | **Qiskit** version of the main result (circuits run on Qiskit Aer with parameter-shift gradients), plus tools that compare Qiskit and TorchQuantum numerically. |
| `experiment/mirror_tie_check/` | Mirror-tie / loss-floor diagnostics. |
| `experiment/bp_variance/` | Barren plateaus: gradient variance vs. number of qubits and circuit depth (pure numpy, no GPU needed). |
| `experiment/eqnn_tfim/` | Small equivariant-QNN experiments on the TFIM (has its own `requirements.txt`). |
| `experiment/paper_reproduce/` | Reproduction of the QPA paper: `QPA_authors_original/` (the authors' code, unmodified) and `lora/charlie_gpt2_lora/` (GPT-2 LoRA baseline). |
| `experiment/plot_scripts/`, `tools/` | Plotting-only scripts (no training). |
| `experiment/classmate_ian/` | Code by our teammate Ian, kept as is. |
| `results/` | Numerical results of each experiment (CSV, logs, summary JSON). |
| `figures/` | Figures used in the report (PNG / PDF). |
| `20261205_eqpa_result/` | Consolidated results: `result.md` (all numbers), `data/eqpa_results_summary.json`, and `data/runs_json/` (summary, epoch metrics and config of all 264 runs). See that folder's `README.md` for the figure mapping. |
| `shared_for_classmates/` | Trimmed-down code previously shared with classmates (includes the `qiskit_code/` demo). |

Each experiment package has its own `README_JOB.md` or `README.md` with step-by-step instructions (mostly written in Chinese).

## Environment

All training was run on NCHC **Nano4** (Slurm, H200 GPUs). Tested versions:

- Python 3.9.13 (required by `transformers 4.20.0` / `tokenizers 0.12.1`)
- `torch 2.5.1` (CUDA 12.1), `transformers 4.20.0`, `datasets 2.19.2`, `numpy 1.26.4`; full list in `experiment/eqpa_fig2/v1/gpt2/requirements.txt`
- `torchquantum 0.1.7`, `qiskit 0.45.0`, `qiskit-aer 0.13.0`, `qiskit_ibm_runtime 0.16.0`
- The Gemma packages use `transformers 4.44.2` instead

## How to reproduce

1. **Create the base environment.** Create a conda env named `lora39` (Python 3.9.13), run `pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121`, then `pip install -r experiment/eqpa_fig2/v1/gpt2/requirements.txt`. Every package's `setup.sh` looks for it at `~/miniconda3/envs/lora39` by default.
2. **Start with `experiment/eqpa_fig2/v1/gpt2/`.** Copy the folder to `~/work/eqpa_fig2/gpt2` and run `bash setup.sh` on the login node. It creates `.venv` (inheriting `lora39`), installs TorchQuantum 0.1.7 and Qiskit, downloads the GPT-2 weights (548 MB) via `get_data.sh`, and verifies the weights, tokenizer and WikiText-2 against SHA256 checksums. WikiText-2 and the tokenizer are already in `data/`.
3. **Other packages.** The `setup.sh` of v2_sharing and of `eqpa_test/*` symlinks `.venv` and `data` to `~/work/eqpa_fig2/gpt2`, so step 2 must be done first. If your path differs, edit `OLD=` at the top of `setup.sh`.
4. **Gemma.** Accept the license of `google/gemma-2-2b` (or `google/gemma-2b`) on Hugging Face, then `export HF_TOKEN=...` before running `setup.sh`. The token is only read from the environment and never written to disk.
5. **Submit jobs.** In every package, first submit `job_quick.sbatch` (a few-minute quick test), then `job_pack.sbatch <row numbers of sweep.tsv…>` (0-based).
6. **Plot.** Use the package's `tools/plot_*.py` or `experiment/plot_scripts/`. The mapping from figures to scripts is in `20261205_eqpa_result/README.md`.

### Running on another cluster

- `<NANO4_USER>` and `<NANO4_ACCOUNT>` in the sbatch files and READMEs are placeholders: replace them with your own username and project account. Also change `--partition=8gpus` to a partition on your cluster.
- Without Slurm, run `python run.py --quick` (quick test) or `python run.py --task <n>` (row n of `sweep.tsv`, 0-based; see `python run.py --help` for other options). The GPT-2 quick test takes about 5 minutes on a laptop CPU.

## Not included in this repository

- Model checkpoints (`*.pt`, about 12 GB) and GPT-2 / Gemma weights: downloaded by `get_data.sh` / `setup.sh`.
- `*.tgz` result archives: their contents are already extracted next to them (`outputs/`, `logs/`, `results/`).
- `torchquantum-0.1.7.tar.gz`: `setup.sh` downloads it from the GitHub release if it is missing.

## Credits

- `experiment/paper_reproduce/QPA_authors_original/`: original code by the QPA authors (`CYLphysics/QPA` @ `f98604f`); please follow the license of the original repository.
- The MLP sharing mapper idea comes from our teammate Ian (`experiment/classmate_ian/`).
