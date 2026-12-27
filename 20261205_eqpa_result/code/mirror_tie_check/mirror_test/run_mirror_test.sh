#!/bin/bash
# sec 17.5 (a) + 17.6 checks. CPU only, ~1 min. Run on Nano4 from ~/work/mirror_test
cd ~/work/mirror_test
PY=$HOME/work/eqpa_fig2/gpt2/.venv/bin/python
echo "== adapters found:"; ls -d ~/work/*/*/outputs/lora_r4 ~/work/*/outputs/lora_r4 2>/dev/null
G=$(ls ~/work/eqpa_fig2/gpt2/outputs/lora_r4/adapter_final.pt 2>/dev/null | head -1)
M=$(ls ~/work/eqpa_fig2/gemma-2-2b/outputs/lora_r4/adapter_final.pt ~/work/fig2_gemma_check/outputs/lora_r4/adapter_final.pt 2>/dev/null | head -1)
echo "gpt2: $G"; echo "gemma: $M"
[ -n "$G" ] && $PY mirror_energy.py --adapter "$G" --label gpt2 --chunks 256,512,1024,2048,4096,8192 | tee rho_gpt2.tsv
[ -n "$M" ] && $PY mirror_energy.py --adapter "$M" --label gemma-2-2b --chunks 1024,4096,8192,16258,32768,65536 | tee rho_gemma.tsv
$PY mapper_init.py --qubits 7,10 --chunk 2048 | tee mapper_init.tsv
