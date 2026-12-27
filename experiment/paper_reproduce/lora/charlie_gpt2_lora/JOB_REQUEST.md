# Job request

**Requester:** Charlie            **Date:** 2026-11-16        **Needed by:** QIS final project
**Purpose (1–2 lines):** Reproduce arXiv:2410.09846v2 Table 2, row 1: GPT-2 + plain LoRA on `lm_head`
(rank 4, 204,100 trainable parameters, paper PPL 1.595), 3 epochs on WikiText-2 raw, on an H200.

## How to run
- Quick test:  `python run.py --quick`          (expected time: ~3 min on an H200; 4 min 43 s on a laptop CPU, measured)
- Full run:    `python run.py`                  (writes `outputs/full/`)
- Resume:      `python run.py --resume`         (continues from the last completed epoch)

`--quick` runs the whole pipeline small: (1) the authors' smoke mode, 40 updates + 10 test batches with a
full-run time projection; (2) the real full-run code path (epoch loop, test, checkpoints, summary, adapter export)
on 24 train / 8 test rows for 2 epochs; (3) a resume from the epoch-1 checkpoint, checked against (2).
The verdict is in `outputs/quick/quick_report.json`.

## Environment
- Python version tested: 3.9.13 (needed for transformers 4.20.0 / tokenizers 0.12.1)
- requirements.txt included: yes (torch 2.5.1 from the cu121 index, installed by `setup.sh`)
- Extra setup: `bash setup.sh` on the login node (conda env `lora39`, pip installs, runs `get_data.sh`
  to download the 548 MB GPT-2 weights with SHA256 checks). WikiText-2 (13 MB) is in `data/`.

## Resources
- GPU: 1. Batch size 1, so more GPUs would not help.
- GPU memory needed: ~1.2 GB peak (measured: 0.74 GiB training, 1.18 GiB test).
- Expected run time: about 1–1.5 h. The same full run took 1.55 h on an RTX 3060 laptop GPU
  (5,521 s of training + test, 2026-11-15). `job.sbatch` asks for 4 h on `8gpus`, i.e. ≤ 4 GPU-hours.
- Disk for outputs: ~15 MB (3 epoch checkpoints of 2.5 MB, adapter 0.8 MB, JSON). Plus 0.6 GB for the weights.

## Sweeps
- None. One run.

## What I want back
- `outputs/full/summary.json` (final test PPL), `epoch_metrics.json`, `run_config.json`, `adapter_final.pt`,
  `outputs/quick/quick_report.json`, and `slurm_<jobid>.log`.
- Delete afterwards: `data/gpt2/pytorch_model.bin`, the conda env if not reused, `outputs/.hf_home`.

## Checklist
- [x] Runs on my laptop with `--quick`, start to finish, with no errors (CPU, via `--cpu-shim`, see below)
- [x] No notebook/Colab code, no absolute paths, no plt.show(), no input()
- [x] No internet needed during run.py (HF offline mode is forced)
- [x] All results written under outputs/
- [x] Checkpoint + --resume (per epoch; the run is expected to be under 4 h anyway)
- [x] No secrets in the folder

---

## Operator commands (Nano4)

```powershell
# on the PC (PowerShell), from the folder that contains charlie_gpt2_lora/
scp -P 2222 -r charlie_gpt2_lora <NANO4_USER>@nano4.nchc.org.tw:~/work/charlie_gpt2_lora
```
```bash
# on the Nano4 login node
cd ~/work/charlie_gpt2_lora
bash setup.sh                                   # once
sbatch -p dev -t 00:30:00 job.sbatch --quick    # quick test; read slurm_<id>.log, look for "status": "PASS"
sbatch job.sbatch                               # full run
squeue -u $USER ; tail -n 30 slurm_<id>.log     # monitor
sbatch job.sbatch --resume                      # only if it timed out / the node failed
```
```powershell
# back on the PC
scp -P 2222 -r "<NANO4_USER>@nano4.nchc.org.tw:~/work/charlie_gpt2_lora/outputs" .
scp -P 2222 "<NANO4_USER>@nano4.nchc.org.tw:~/work/charlie_gpt2_lora/slurm_*.log" .
```

## What was (and was not) changed

- `src/train.py` is **byte-identical** to the script that produced the 2026-11-15 reference run
  (sha256 `d18f9f309628ccb210f85fab8da889ff00b89895eded94a42866be31d0d314cb`, recorded in that run's `run_config.json`).
- `run.py` only fixes the paper hyperparameters (the same flags as the original `run.ps1`), passes relative
  `data/` and `outputs/` paths, forces Hugging Face offline mode, sets CPU threads from `SLURM_CPUS_PER_TASK`
  and builds the quick test.
- `tools/cpu_shim.py` exists only so the quick test can run on a laptop without an NVIDIA GPU (train.py
  requires CUDA). It turns CUDA calls into CPU no-ops without editing train.py. It is never used on the cluster.

## Suspected issues (flagged, NOT fixed)

1. **The perplexity counts padding.** Every row is padded to 512 tokens with EOS and the labels are the
   input ids, so the padded positions count in the loss (the attention mask is passed, but labels are not set
   to -100). Most WikiText-2 rows are much shorter than 512 tokens, so most scored positions are "predict EOS
   after EOS". That is why the PPL is ~1.6 rather than the ~20–30 usual for GPT-2 on WikiText-2. This copies
   the authors' public code on purpose, so it is the right way to compare with the paper's 1.595, but the
   number is not a standard WikiText perplexity.
2. **Empty rows are kept.** About a third of WikiText-2 raw rows are empty strings; each becomes a sequence
   that is all padding. Same root cause as 1, and also deliberate.
3. **LoRA initialisation.** Both A and B start as N(0, 0.01²). Standard LoRA starts B at zero so the model
   initially equals GPT-2. This follows the authors' `LoRALayer`; the starting offset is tiny, but it is a
   difference from textbook LoRA.
4. **FP16 autocast without a GradScaler.** Very small gradients can underflow to zero in FP16. The run checks
   that LoRA gradients are finite and non-zero, and the reference run trained normally, so probably harmless.
   Also deliberate (copies the authors' script).
5. **Resume depends on absolute paths.** The checkpoint signature stores the resolved model and dataset paths,
   so a resume fails ("Resume settings differ") if the job folder is moved or renamed between the run and the
   resume. Keep it at `~/work/charlie_gpt2_lora`.
6. Minor: `--qpa-file` defaults to `qpa_lora.py`, so the code that searches for `qpa_lora (1).py` never runs.
   Only matters in QPA mode, which this job does not use.

Reference result already obtained on the laptop GPU (2026-11-15): final test loss 0.458774, **PPL 1.58213**
(epochs: 1.59236, 1.58377, 1.58213). The H200 run should land very close but not bit-identical (different GPU).
