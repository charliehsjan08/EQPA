# sourced by the sbatch files: v1 GPT-2 env, never 'source activate' (its paths are stale)
export VIRTUAL_ENV="$HOME/work/eqpa_fig2/gpt2/.venv"; export PATH="$VIRTUAL_ENV/bin:$PATH"; hash -r
export PYTHONPATH="$HOME/work/eqpa_fig2/gpt2/torchquantum${PYTHONPATH:+:$PYTHONPATH}"
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8
