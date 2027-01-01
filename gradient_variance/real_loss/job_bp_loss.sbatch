#!/bin/bash
#SBATCH --job-name=bpL
#SBATCH --account=<YOUR_ACCOUNT>
#SBATCH --partition=<YOUR_PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm_bp_loss_%j.log
# Real-loss barren-plateau test, 4 runs at the same time on one GPU:
#   {qpa, eqpa} x {all: theta + MLP redrawn (main), theta: MLP fixed, only theta redrawn (extra)}
# each over n_mlp 8192..16 (5..14 qubits), 500 draws per point, L = 8, r = 4, s = 0.5.
#   sbatch job_bp_loss.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
nvidia-smi --query-gpu=name,memory.total --format=csv
pids=()
for m in qpa eqpa; do
  for r in all theta; do
    python -u bp_loss.py --method $m --redraw $r --samples 500 > logs/run_${m}_${r}.log 2>&1 &
    pids+=($!); echo "started $m $r (pid $!)"
  done
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
python tools/plot_bp_loss.py --out outputs || fail=1
tar czf bp_loss_results.tgz outputs/*/summary.json outputs/*/*.npz outputs/figures logs
echo "done (fail=$fail): bp_loss_results.tgz"
exit $fail
