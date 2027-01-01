# EQPA: Equivariant Quantum Parameter Adaptation

[QPA](https://arxiv.org/abs/2410.09846) fine-tunes a language model by letting a small quantum circuit and a classical mapper generate its LoRA weights. EQPA changes two parts:

- **Circuit:** RY + CNOT is replaced by RZZ + RX, which respects a Z₂ spin-flip symmetry.
- **Mapper:** an even/odd *sharing* network lets paired weight chunks differ and uses fewer parameters.

The circuit is simulated classically and is used only in training. The result is an ordinary LoRA model.

![Test perplexity against parameters, and the circuit and mapper compared separately](assets/results.png)

On GPT-2, EQPA has a lower test perplexity than QPA at all six sizes, with about 19,000 fewer parameters. Most of the gain comes from the mapper; the effect of the circuit alone is not settled (right panel).

## Folders

| Folder | Runs |
|---|---|
| `gpt2/` | LoRA, QPA, and EQPA without sharing, on GPT-2. **Its `setup.sh` builds the environment the other folders use.** |
| `gpt2_sharing/` | EQPA with sharing, on GPT-2 (main result) |
| `gpt2_qpa_sharing/` | the original QPA circuit with the sharing mapper (control) |
| `gemma-2-2b/` | LoRA, QPA, and EQPA without sharing, on Gemma-2-2B |
| `gemma-2-2b_sharing/` | EQPA with sharing, on Gemma-2-2B |
| `gradient_variance/` | barren-plateau test: gradient variance of both circuits |

## Set up

Needs Linux, conda, and an NVIDIA GPU for full runs. Python must be 3.9, because `transformers 4.20.0` requires it.

**1. Base environment**

```bash
git clone https://github.com/charliehsjan08/EQPA.git
cd EQPA
conda create -n lora39 python=3.9.13 -y
conda activate lora39
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r gpt2/requirements.txt
```

**2. GPT-2** (adds TorchQuantum and Qiskit, downloads the 548 MB weights, checks all files)

```bash
cd gpt2
LORA39_PYTHON=$(which python) bash setup.sh
```

**3. The folders that reuse it**

```bash
cd ../gpt2_sharing && bash setup.sh
cd ../gpt2_qpa_sharing && bash setup.sh
```

**4. Gemma-2-2B** (optional, about 10 GB). Accept the licence of [google/gemma-2-2b](https://huggingface.co/google/gemma-2-2b) first.

```bash
cd ../gemma-2-2b
read -s -p "HF token: " HF_TOKEN; export HF_TOKEN
LORA39_PYTHON=$(which python) bash setup.sh
cd ../gemma-2-2b_sharing && bash setup.sh
```

## Run

In every new terminal, load the environment from inside the folder you want to run:

```bash
cd gpt2_sharing
source ../env.sh gpt2          # use gemma-2-2b for the two Gemma folders
```

**Quick test first.** It checks the circuits, does a few training steps, and prints the projected time of a full run.

```bash
python run.py --quick          # in gpt2_qpa_sharing: python run.py --check
```

**One full run:**

```bash
# gpt2/ or gemma-2-2b/
python run.py --method lora --rank 4
python run.py --method qpa  --chunk 2048
python run.py --method eqpa --chunk 2048

# gpt2_sharing/ or gemma-2-2b_sharing/
python run.py --chunk 2048 --sharing 0.5

# gpt2_qpa_sharing/
python run.py --method qpa_share --chunk 2048 --sharing 0.5
```

| Option | Meaning |
|---|---|
| `--chunk` | weights generated per basis state (n_mlp). A larger chunk means fewer qubits and more parameters. |
| `--sharing` | fraction `s` of even channels in the mapper, 0 to 1 |
| `--rank` | LoRA rank |
| `--depth` | circuit layers `L` (default 8) |
| `--task N` | run row `N` of `sweep.tsv`, counted from 0 |
| `--resume` | continue from the last finished epoch (not in `gpt2_qpa_sharing`) |

The results use rank 4 and `s = 0.5` on GPT-2, and rank 16 and `s = 0` on Gemma-2-2B.

**All runs of a figure, with Slurm.** Replace `<YOUR_ACCOUNT>` and `<YOUR_PARTITION>` in the `.sbatch` files, then:

```bash
sbatch job_quick.sbatch
sbatch job_pack.sbatch 0 1 2 3 4 5     # rows of sweep.tsv, in parallel on one GPU
```

On an H200, six GPT-2 runs in parallel took about 5 hours.

### Output

Each run writes to `outputs/<run name>/`: `summary.json` (final test perplexity and parameter count), `epoch_metrics.json`, `run_config.json` and checkpoints.

```bash
python tools/plot_fig2_left.py         # gpt2/
python tools/plot_fig2_gemma.py        # gemma-2-2b/
python tools/plot_fig2_v2.py           # the two EQPA sharing folders
python tools/summarize.py              # gpt2_qpa_sharing/
```

## Gradient variance

The circuit-only test needs just NumPy, and no GPU:

```bash
cd gradient_variance
python bp_variance.py --mode check                                        # adjoint gradient vs. finite differences
python bp_variance.py --mode n --depths 2n --obs zz --nmax 10 --samples 100   # small scan
sbatch job_bp.sbatch                                                      # full scan, 30–45 min
python plot_bp.py --csv-dir results --fig-dir figures                     # after the full scan
```

The test on the real GPT-2 training loss needs `gpt2/` set up and a GPU:

```bash
cd gradient_variance/real_loss
bash setup.sh && source env.sh
python bp_loss.py --check --method eqpa --chunks 8192 256 16
sbatch job_bp_loss.sbatch
```

EQPA keeps larger gradients for a local cost. On the real loss, neither circuit has a barren plateau up to 14 qubits.

## Limits

- One seed per setting, so differences of a few thousandths are within noise.
- On Gemma-2-2B, EQPA uses about the same number of parameters as QPA but a higher rank (16 against 4). Its rank and `s` were chosen from sweeps on test perplexity.
- Exact statevector simulation: no shot noise or hardware noise.

## Credits

Course project in Quantum Information Science, National Taiwan University, 2026, by Cheng-Yen Hsieh, Yi-An Zheng, Ji-Yang Lin and Bo-Sen Wu. The sharing mapper was proposed by Yi-An Zheng. Developed with AI assistance (Claude).

`qpa_lora.py` and the training setup build on the authors' QPA code, [CYLphysics/QPA](https://github.com/CYLphysics/QPA) (commit `f98604f`). WikiText-2 is distributed under CC BY-SA. Computing time was provided by NCHC (Nano4).
