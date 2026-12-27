# EQPA / QPA / LoRA: Fig. 2 experiment data package

This folder contains only **raw data, figures and code**, for classmates to analyze and write their own reports. It contains no analysis conclusions or report text.
Paper: QPA (Quantum Parameter Adaptation), arXiv:2410.09846v2, Fig. 2 (test perplexity vs. trainable parameters).

## 1. Folder layout

```
shared_for_classmates/
├── README.md                         ← this file
├── data/
│   ├── gpt2/
│   │   ├── v1_fig2_gpt2_results.csv        final results of LoRA ×6, QPA ×6, EQPA v1 ×6 (one row per run)
│   │   ├── v2_fig2_gpt2_results.csv        final results of EQPA v2 ×6 (plus the same LoRA ×6, QPA ×6)
│   │   ├── runs_v1/<run>/                    summary.json, run_config.json, epoch_metrics.json of each run
│   │   ├── runs_v2/<run>/                    same (EQPA v2)
│   │   └── logs/eqpa_v1_lora_qpa/, logs/eqpa_v2/   Slurm logs from Nano4 and each run's task_<row>.log
│   └── gemma-2-2b/
│       ├── v1_fig2_gemma-2-2b_results.csv  LoRA ×6, QPA ×6, EQPA v1 |+⟩ⁿ ×6, EQPA v1 |0⟩ⁿ ×6
│       ├── v2_fig2_gemma-2-2b_results.csv  final results of EQPA v2 ×6 (plus the same LoRA ×6, QPA ×6)
│       ├── runs_v1/<run>/, runs_v2/<run>/
│       └── logs/eqpa_v1_lora_qpa/, logs/eqpa_v2/
├── figures/
│   ├── v1_fig2_gpt2_eqpa.png/.pdf          GPT-2: LoRA + QPA + EQPA v1 (title "without Sharing")
│   ├── v2_fig2_gpt2_eqpa.png/.pdf          GPT-2: LoRA + QPA + EQPA v2 (title "with Sharing")
│   ├── v1_fig2_gemma-2-2b_eqpa.png/.pdf    gemma-2-2b: LoRA + QPA + EQPA v1 (|+⟩ⁿ and |0⟩ⁿ)
│   ├── v2_fig2_gemma-2-2b_eqpa.png/.pdf    gemma-2-2b: LoRA + QPA + EQPA v2
│   └── plot_scripts/make_fig2.py        redraws all the figures and CSVs above from the JSON in runs_v1/ and runs_v2/ (needs only matplotlib)
└── code/
    ├── env_lora39/                      base conda env (python 3.9.13, torch 2.5.1+cu121, transformers 4.20.0)
    ├── eqpa_v1/gpt2/, eqpa_v1/gemma-2-2b/   Nano4 job packages for LoRA / QPA / EQPA v1
    └── eqpa_v2/gpt2/, eqpa_v2/gemma-2-2b/   Nano4 job packages for EQPA v2
```

(`data/gpt2/runs/` is an empty folder and can be ignored.)

## 2. Run names

| Name | Method | Varied quantity |
| --- | --- | --- |
| `lora_r{1,2,4,8,16,32}` | LoRA | rank r |
| `qpa_n{...}` | QPA (the authors' original code, circuit = RY + CNOT, initial state \|0⟩ⁿ) | chunk size n_mlp |
| `eqpa_n{...}` | EQPA v1: the authors' QPA with only the circuit replaced by E1 (initial state \|+⟩ⁿ, L × [open-chain RZZ → RX on every qubit]) | n_mlp |
| `eqpa0_n{...}` | EQPA v1 with the E1 circuit but initial state \|0⟩ⁿ (gemma-2-2b only) | n_mlp |
| `eqpa_v2_s0.5_n{...}` | EQPA v2: E1 circuit + even/odd sharing mapper (sharing s = 0.5) in place of the dense mapping MLP | n_mlp |

n_mlp: 256, 512, 1024, 2048, 4096, 8192 for GPT-2; 1024, 4096, 8192, 16258, 32768, 65536 for gemma-2-2b.
The number of qubits is determined by n_mlp (the `qubits` column in the CSV). The EQPA v2 sharing mapper is based on (the idea of) our teammate Ian's 2026-11-25 version and reimplemented here; temperature is not included.

## 3. Training settings

| Item | GPT-2 | gemma-2-2b |
| --- | --- | --- |
| Base model | `gpt2` (HF) | `google/gemma-2-2b` (HF, license must be accepted) |
| Dataset | WikiText-2-raw-v1 | WikiText-2-raw-v1 |
| Adapter location | `lm_head` only | `lm_head` only |
| Epochs | 3 | 5 |
| Learning rate | 1e-5, linear decay to 0, **no warmup** | same |
| Optimizer | AdamW (transformers legacy), eps 1e-6, weight decay 0 | same |
| Batch size / seq length | 1 / 512 | 1 / 512 |
| Dropout | 0.05 | 0.0 |
| Precision | fp16 autocast (train), fp32 (eval) | bf16 autocast (train), fp32 (eval) |
| LoRA α | 2r | 2r |
| QPA / EQPA | rank 4, circuit depth L = 8 | rank 4, L = 8 |
| Seed | 2025 | 2025 |
| GPU | NCHC Nano4, NVIDIA H200 | same |

The full settings are in each run's `run_config.json` (including package versions, parameter counts and the command line). Per-epoch train loss / test PPL are in `history` of `summary.json` and in `epoch_metrics.json`.
`train_hours` (CSV) is wall time; several runs share one GPU at the same time (`job_pack.sbatch`), so this time cannot be used directly to compare the speed of single runs.

## 4. Known limitations

- Each setting was run with **only 1 seed** (2025); there are no error bars.
- There is no ablation with q fixed to a constant.
- The LR is 1e-5 throughout (the value the paper's Table 4 gives for LoRA and QPA). QPA / EQPA results at this LR differ slightly from the paper; tests with higher LRs are not in this package.
- The second panel of the paper's Fig. 2 is labeled Gemma; here we use `google/gemma-2-2b`.
- At evaluation time the QPA/EQPA basis features are regenerated on every forward pass (as in the authors' code); see `basis_features` in `run_config.json`.

## 5. Re-running on Nano4

Paths follow the original job locations: v1 in `~/work/eqpa_fig2/<panel>`, v2 in `~/work/eqpa_v2/<panel>` (v2's `setup.sh` links directly to v1's `.venv` and `data`).
Replace `<PROJECT_ID>` in the Slurm scripts with your own project account; `<USER>` in the logs is the original account name, masked.

1. **Base env** (once): copy `code/env_lora39/` to Nano4, run `cp -r ../eqpa_v1/gpt2/data .` (tokenizer + WikiText-2; the weights are downloaded by `get_data.sh`), then `bash setup.sh`. This creates the conda env `lora39`.
2. **EQPA v1 / LoRA / QPA** (example: GPT-2):
   ```
   cd ~/work/eqpa_fig2/gpt2
   bash setup.sh                 # .venv = lora39 + TorchQuantum 0.1.7 + Qiskit 0.45
   sbatch job_quick.sbatch       # quick test, including the circuit self-test
   sbatch job_pack.sbatch 0 1 2 3 4 5    # numbers = rows of sweep.tsv; runs in the same job share 1 GPU at the same time
   ```
   gemma-2-2b: `export HF_TOKEN=...` before `setup.sh` (downloads ~10 GB of weights); `job_pack.sbatch` uses 2 GPUs, with grouping examples in the file header.
   p_8gpus allows at most 4 running / 9 queued jobs per user, so `job_pack.sbatch` packs several runs into one job.
3. **EQPA v2**: after the v1 setup is done
   ```
   cd ~/work/eqpa_v2/gpt2
   bash setup.sh
   Q=$(sbatch --parsable job_quick.sbatch); sbatch --dependency=afterok:$Q job_pack.sbatch 0 1 2 3 4 5
   ```
4. Resubmitting the same rows of an interrupted run resumes from the last completed epoch. Results are written to `outputs/<run>/`.
5. **Plotting** (a laptop is enough; it only reads JSON, no GPU needed):
   ```
   python figures/plot_scripts/make_fig2.py --out figures \
       --gpt2-v1 data/gpt2/runs_v1 --gpt2-v2 data/gpt2/runs_v2 \
       --gemma22b-v1 data/gemma-2-2b/runs_v1 --gemma22b-v2 data/gemma-2-2b/runs_v2
   ```
   This writes `<version>_fig2_<model>_eqpa.png/.pdf` and `<version>_fig2_<model>_results.csv`. The v2 figures reuse the LoRA / QPA runs from the v1 folder of the same model. The generated CSVs are identical to `data/*/*.csv` (checked).

### Code files

| File | Contents |
| --- | --- |
| `qpa_src/qpa_lora.py` | The authors' original file, identical to GitHub `CYLphysics/QPA` @ f98604f |
| `qpa_src/eqpa_lora.py` | The same file with only `class QLayer` changed (E1 circuit) |
| `qpa_src/eqpa_zero_lora.py` | Same, with initial state \|0⟩ⁿ (`eqpa0` for gemma-2-2b) |
| `qpa_src/eqpa_v2_lora.py` | `eqpa_lora.py` + sharing mapper (replacing the MLP of `QT_HyperNet`) |
| `src/train.py` | Training / evaluation script |
| `run.py` | Entry point: `--quick`, `--task N` (a row of `sweep.tsv`) or `--method/--rank/--chunk` |
| `sweep.tsv` | One row per run |
| `tools/check_circuits.py`, `tools/check_v2.py` | Self-tests of circuits / parameter counts / gradients (run by the quick test) |
| `setup.sh`, `constraints.txt`, `torchquantum-0.1.7.tar.gz` | Environment setup |
| `job_quick.sbatch`, `job_pack.sbatch`, `job_sweep.sbatch` | Slurm scripts |
| `data/` | WikiText-2 and the GPT-2 tokenizer (no model weights) |

## 6. Run times (Nano4, H200)

The numbers come from each run's `summary.json`: `total_training_seconds` (train) and `total_evaluation_seconds` (test-set eval at the end of each epoch, fp32). Every run finished in one go, without being resumed after an interruption.
Median s/update is the median of each epoch's `median_seconds_per_update` (batch 1, so 1 update = 1 sequence).

Note: these are wall times with **several runs sharing one GPU at the same time**, not the speed of a run with a GPU to itself. LoRA also finished earlier, which changed the load on the same GPU afterwards, so times cannot be compared directly as speeds across methods. For reference: GPT-2 LoRA r4 alone on one H200 (the 2026-11-16 reproduction job) took 17 min 38 s, versus 0:40 with 6 runs at the same time.

**GPT-2, LoRA / QPA / EQPA v1**: 3 Slurm jobs, each running 6 runs at the same time on 1 H200 (LoRA ×2, QPA ×2, EQPA ×2). 2026-11-18.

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

**gemma-2-2b, LoRA / QPA / EQPA v1 (|+⟩ⁿ, |0⟩ⁿ)**: 4 Slurm jobs, each with 2 H200s and 6 runs, 3 runs at the same time per GPU. 2026-11-20.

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

**GPT-2, EQPA v2**: 1 Slurm job, 6 runs at the same time on 1 H200. 2026-11-26.

| run | epochs | train (h:mm) | eval (h:mm) | train + eval (h:mm) | median s/update |
| --- | ---: | ---: | ---: | ---: | ---: |
| `eqpa_v2_s0.5_n256` | 3 | 6:02 | 0:13 | 6:15 | 0.227 |
| `eqpa_v2_s0.5_n512` | 3 | 5:46 | 0:13 | 5:59 | 0.212 |
| `eqpa_v2_s0.5_n1024` | 3 | 5:21 | 0:12 | 5:34 | 0.191 |
| `eqpa_v2_s0.5_n2048` | 3 | 4:55 | 0:13 | 5:08 | 0.170 |
| `eqpa_v2_s0.5_n4096` | 3 | 4:21 | 0:12 | 4:33 | 0.146 |
| `eqpa_v2_s0.5_n8192` | 3 | 3:41 | 0:10 | 3:52 | 0.120 |

**gemma-2-2b, EQPA v2**: 1 Slurm job, 2 H200s and 6 runs, 3 runs at the same time per GPU. 2026-11-26 to 27.

| run | epochs | train (h:mm) | eval (h:mm) | train + eval (h:mm) | median s/update |
| --- | ---: | ---: | ---: | ---: | ---: |
| `eqpa_v2_s0.5_n1024` | 5 | 10:54 | 0:56 | 11:49 | 0.237 |
| `eqpa_v2_s0.5_n4096` | 5 | 9:20 | 0:54 | 10:14 | 0.195 |
| `eqpa_v2_s0.5_n8192` | 5 | 8:37 | 0:55 | 9:32 | 0.167 |
| `eqpa_v2_s0.5_n16258` | 5 | 8:27 | 0:51 | 9:18 | 0.172 |
| `eqpa_v2_s0.5_n32768` | 5 | 7:27 | 0:54 | 8:21 | 0.142 |
| `eqpa_v2_s0.5_n65536` | 5 | 6:40 | 0:51 | 7:31 | 0.129 |
