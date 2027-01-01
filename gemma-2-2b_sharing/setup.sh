#!/bin/bash
# Run once, after ../gemma-2-2b/setup.sh. Links the Python environment, WikiText-2 and model weights of ../gemma-2-2b.
set -euo pipefail
cd "$(dirname "$0")"
for item in .venv data; do
    [ -e "../gemma-2-2b/$item" ] || { echo "Missing ../gemma-2-2b/$item. Run 'bash setup.sh' in ../gemma-2-2b first."; exit 1; }
    [ -e "$item" ] || ln -s "../gemma-2-2b/$item" "$item"
done
mkdir -p logs
source ../env.sh gemma-2-2b
python -c "import sys, torch, transformers, torchquantum as tq; print(sys.executable, '| torch', torch.__version__, '| transformers', transformers.__version__, '| torchquantum', tq.__version__)"
echo "Setup done. Next: source ../env.sh gemma-2-2b && python run.py --quick"
