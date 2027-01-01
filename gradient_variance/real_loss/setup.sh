#!/bin/bash
# Run once, after ../../gpt2/setup.sh. Links WikiText-2 and the GPT-2 weights.
set -euo pipefail
cd "$(dirname "$0")"
[ -e ../../gpt2/data/gpt2/pytorch_model.bin ] || { echo "Run 'bash setup.sh' in ../../gpt2 first."; exit 1; }
[ -e data ] || ln -s ../../gpt2/data data
mkdir -p logs outputs
echo "Setup done. Next: source env.sh && python bp_loss.py --check --method eqpa --chunks 8192 256 16"
