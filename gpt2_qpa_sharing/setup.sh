#!/bin/bash
# Run once, after ../gpt2/setup.sh. Links the Python environment, WikiText-2 and model weights of ../gpt2.
set -euo pipefail
cd "$(dirname "$0")"
for item in .venv data; do
    [ -e "../gpt2/$item" ] || { echo "Missing ../gpt2/$item. Run 'bash setup.sh' in ../gpt2 first."; exit 1; }
    [ -e "$item" ] || ln -s "../gpt2/$item" "$item"
done
mkdir -p logs
source ../env.sh gpt2
python -c "import sys, torch, transformers, torchquantum as tq; print(sys.executable, '| torch', torch.__version__, '| transformers', transformers.__version__, '| torchquantum', tq.__version__)"
echo "Setup done. Next: source ../env.sh gpt2 && python run.py --check"
