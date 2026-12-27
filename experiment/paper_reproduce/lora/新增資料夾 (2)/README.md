# GPT-2 plain LoRA: reproducing the paper's first row, with installation notes

The target is the first row of Table 2 on page 8 of `2410.09846v2.pdf`: **GPT-2 + LoRA, 204,100 trainable parameters, paper PPL 1.595**. No QPA, quantum circuit or hypernetwork is used. Settings follow Section 4 on page 7 of the same PDF and Table 4 in Appendix C on page 16.

## Settings actually used

| Item | Setting used | Source |
|---|---|---|
| Model | Standard Hugging Face `gpt2`, 12 layers, hidden size 768, vocab 50,257 | Authors' training code |
| Where training happens | Plain LoRA added only to `lm_head`; all original GPT-2 weights frozen | Paper Section 4 |
| LoRA rank | 4 | Section 4.1 and the 204,100 parameters in Table 2 |
| α | 8, i.e. 2r; effective scaling α/r = 2 | Table 4 |
| LoRA dropout | 0.05 | GPT-2 LoRA column of Table 4 |
| Trainable parameters | A: 50,257 × 4; B: 4 × 768; 204,100 in total | Matches the count in the paper's text |
| Optimizer | The authors' version of the Transformers AdamW update | Original `train.py` and the installed Transformers 4.20.0 |
| AdamW details | betas=(0.9,0.999), epsilon=1e-6, weight decay=0, bias correction on | Defaults of the old Transformers AdamW |
| Learning rate | 1e-5 | Table 4 |
| Scheduler | Linear decay from 1e-5 to 0 | Table 4 |
| LR warmup | 0 steps | Table 4 |
| Training batch size | 1; no gradient accumulation | Table 4 |
| Epochs | 3 | Table 4 |
| Total training updates | 36,718 × 3 = 110,154 | Full WikiText-2 raw train split |
| Dataset | `wikitext` / `wikitext-2-raw-v1` | Authors' training code |
| Tokenization | Each line independently, truncated or padded to 512 tokens; empty lines kept | Authors' training code; Table 4 does not list the length |
| Test batch size | 2, 2,179 batches in total | Authors' training code |
| Precision | Training with FP16 autocast and FP32 weights, no GradScaler; testing in FP32 | Follows the authors' training code |
| Random seed | 2025 | Authors' training code |
| Hardware | NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB | Checked locally |

GPT-2's own attention / embedding / residual dropout stays at the model's configured 0.1. The 0.05 in the table refers to the **added LoRA branch**. Freezing weights does not turn off the base model's dropout: training uses `train()` and testing uses `eval()`.

The original project's `C:\Users\a0909\source\repos\QPA\train.py` uses QPA by default, so it was not run directly. The `train.py` in this folder is based on `train_GPT2.py` from the download folder, changed to use plain LoRA by default and local asset paths, with an added trainable-parameter check, progress logging, and dropout included in the resume-settings check. The original files were not overwritten.

The plain LoRA class in the authors' `qpa_lora.py` uses dropout 0, and `LoRAGPT2` contains code that sets the base parameters to `requires_grad=True`. Copying it directly would not guarantee agreement with the paper. This run uses **the dropout 0.05 from Table 4** and freezes all base parameters as the paper describes; the code checks that only A and B are trainable.

## How the PPL is compared

This run follows the evaluation in the authors' public code: each line is padded to 512 tokens with EOS as padding, **and padding positions still count in the labels and the loss**; the test loss is the arithmetic mean of the batch losses, and PPL = exp(mean loss). The attention mask is still passed to the model.

This differs from the standard WikiText PPL that ignores padding, concatenates the full text, or uses a sliding window. The target is the paper's 1.595, but identical hyperparameters alone do not guarantee an identical result; the paper also does not describe every data-processing detail. This run explicitly records which parts follow the public code. A smoke-test PPL is not a reproduction result: look at the full test value after epoch 3. No checkpoint is selected using the test set.

## Local preparation already done

The existing working environment was used:

```text
Python 3.9.13
PyTorch 2.5.1+cu121
Transformers 4.20.0
Datasets 2.19.2
NumPy 1.26.4
GPU: RTX 3060 Laptop GPU
```

This run reuses the Python environment of the original QPA folder, but plain LoRA mode **does not import TorchQuantum and does not need Qiskit**. The existing model and data were copied into this folder's `assets/`; training needs no downloads and does not modify the original cache. Sources, record counts and SHA256 values are recorded in `asset_manifest.json`.

```text
assets/gpt2/                      GPT-2 model, config and tokenizer
assets/wikitext-2-raw-v1/          train 36,718 / validation 3,760 / test 4,358
train.py                         training script for this run
run.ps1                          launch command with this run's fixed settings
status.ps1                       shows progress
requirements.txt                 packages needed for plain LoRA
runs/smoke/                      smoke-test records; not the final result
runs/full/                       full training, per-epoch checkpoints, final result
training.log                     log of the full run
```

## Installing from a clean environment

The job that was running locally already works with the existing environment, so **there is no need to reinstall during training**. The steps below are for rebuilding later. The Tokenizers package for this old Transformers version needs 64-bit Python 3.9.

1. Install 64-bit Python 3.9.13 and an NVIDIA driver with CUDA support. The Python installer is on the [official Python download page](https://www.python.org/downloads/release/python-3913/). NVIDIA driver 595.79 + CUDA PyTorch 12.1 was verified to work; no separate CUDA Toolkit is needed.

2. Open PowerShell, go to this folder, and create a separate environment:

```powershell
Set-Location 'C:\Users\a0909\Documents\Codex\2026-11-15\new-chat-2\outputs\gpt2-lora-reproduction'
$python39 = 'C:\Users\a0909\AppData\Local\Programs\Python\Python39\python.exe'
& $python39 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If Python 3.9 is installed elsewhere, change `$python39`. Installing packages needs internet access; the prepared `assets/` do not need to be downloaded again.

3. Check the GPU:

```powershell
nvidia-smi
& .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

You should see `2.5.1+cu121`, `True`, and the RTX 3060 Laptop GPU.

## Running

**Do not start a second copy while a full run is already in progress.** A new run also refuses to overwrite a non-empty output directory.

Run in the foreground, keeping the PowerShell window open:

```powershell
.\run.ps1
```

`run.ps1` prefers this folder's `.venv`; without it, it uses the existing local QPA `.venv`. You can also specify it explicitly:

```powershell
.\run.ps1 -Python 'C:\Users\a0909\source\repos\QPA\.venv\Scripts\python.exe'
```

From a normal Windows PowerShell you can start a background process with `.\run.ps1 -Background`. Some tool environments kill child processes when a command ends, so the full training run here used a persistent command session. Keep the computer on, plugged in, and prevent it from sleeping.

The actual training arguments (`run.ps1` also sets offline mode, with 4 CPU threads):

```powershell
& 'C:\Users\a0909\source\repos\QPA\.venv\Scripts\python.exe' -u .\train.py --no-qpa --epochs 3 --rank 4 --dropout 0.05 --learning-rate 1e-5 --train-batch-size 1 --eval-batch-size 2 --seq-length 512 --seed 2025 --log-every 100 --output-dir runs/full
```

The smoke test uses a separate directory and does not resume into the full run:

```powershell
& 'C:\Users\a0909\source\repos\QPA\.venv\Scripts\python.exe' -u .\train.py --no-qpa --smoke --warmup-steps 10 --measure-steps 30 --eval-steps 10 --output-dir runs/smoke_new
```

Here `--warmup-steps` is only **the number of real updates before the smoke test starts timing**, not a learning-rate warmup; the LR warmup in full training is always 0.

## Progress, results and resuming

```powershell
.\status.ps1
Get-Content .\training.log -Tail 20
Get-Content .\runs\full\run_config.json
```

`progress.json` is updated every 100 updates; while the test set is being evaluated, it is normal for the training progress not to change.

- `run_config.json`: full settings, GPU, package versions, code hashes, names of the trainable parameters.
- `epoch_metrics.json`: full test loss / PPL for every epoch.
- `checkpoint_epoch_001.pt` etc.: saved after each epoch's test.
- `checkpoint_latest.pt`: the most recent completed epoch, with A/B, optimizer, scheduler and random states.
- `adapter_final.pt`: the final LoRA A/B weights; does not include GPT-2 itself.
- `summary.json`: created on completion, `status=COMPLETE`; see `final_test_perplexity`.

If the run is interrupted after at least one completed epoch, it can resume from the most recent completed epoch:

```powershell
.\run.ps1 -Resume
```

Resuming requires the same code, model, data and settings. An unfinished epoch is not kept. If the run is interrupted before the first checkpoint, start again with a new output directory.

## Checks passed

The smoke test completed 40 training updates and 10 test batches and passed the checks: CUDA is available, only the 204,100 LoRA parameters are trainable, gradients are finite and non-zero, A/B are actually updated, testing runs, and GPU memory is sufficient. In the smoke test PyTorch's peak allocated memory was about 0.74 GiB for training and 1.18 GiB for testing, not counting display memory used by the desktop and other programs.

The smoke test's rough estimate for full training plus testing was about 2.13 hours, for reference only; the actual time varies with temperature, power and computer load. The paper's PPL is not claimed to be reproduced until the full training has finished.
