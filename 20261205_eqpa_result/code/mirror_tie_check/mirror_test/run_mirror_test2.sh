#!/bin/bash
cd ~/work/mirror_test
PY=$HOME/work/eqpa_fig2/gpt2/.venv/bin/python
$PY mirror_energy.py --adapter ~/work/eqpa_fig2/gpt2/outputs/lora_r4/adapter_final.pt --label gpt2 --chunks 256,512,1024,2048,4096,8192 | tee rho_gpt2.tsv
$PY mirror_energy.py --adapter ~/work/eqpa_fig2/gemma-2-2b/outputs/lora_r4/adapter_final.pt --label gemma-2-2b --chunks 1024,4096,8192,16258,32768,65536 | tee rho_gemma.tsv
$PY mapper_init.py --qubits 7,10 --chunk 2048 | tee mapper_init.tsv
