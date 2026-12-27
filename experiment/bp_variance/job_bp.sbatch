#!/bin/bash
#SBATCH --job-name=bp_var
#SBATCH --account=<NANO4_ACCOUNT>
#SBATCH --partition=8gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm_bp_%j.log
# Barren-plateau gradient variance, QPA vs EQPA circuits (bp_variance.py, numpy statevector, CPU only;
# the GPU is only requested because the 8gpus partition needs one).
# 9 single-threaded processes in parallel: {Var vs n at L=2n, Var vs n at L=8, Var vs L at n=10} x {zz, rand, readout}.
# n = 2..14, L in {1,...,128}, 500 random initializations per point. Expected wall time ~30-45 min.
#   sbatch job_bp.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs results
# reuse the v1 env's python (has numpy); never 'source activate' (see project notes)
export VIRTUAL_ENV="$HOME/work/eqpa_fig2/gpt2/.venv"; export PATH="$VIRTUAL_ENV/bin:$PATH"; hash -r
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -c "import numpy; print('numpy', numpy.__version__)" || exit 1
python -u bp_variance.py --mode check

pids=(); s=0
for obs in zz rand readout; do
  for depth in 2n 8; do
    s=$((s + 1))
    python -u bp_variance.py --mode n --depths $depth --obs $obs --nmax 14 --samples 500 \
        --tag _$obs --seed $((1000 + s)) --out results > logs/n_L${depth}_${obs}.log 2>&1 &
    pids+=($!)
  done
  s=$((s + 1))
  python -u bp_variance.py --mode L --nfix 10 --Ls 1,2,4,8,16,32,64,128 --obs $obs --samples 500 \
      --tag _$obs --seed $((1000 + s)) --out results > logs/L_n10_${obs}.log 2>&1 &
  pids+=($!)
done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done

# merge the per-observable csv files
for base in bp_variance_vs_n_L2n bp_variance_vs_n_L8 bp_variance_vs_L_n10; do
  awk 'FNR==1 && NR!=1 {next} 1' results/${base}_zz.csv results/${base}_rand.csv results/${base}_readout.csv \
      > results/${base}.csv
done
tar czf bp_results.tgz results logs
echo "done (failed=$failed); results in bp_results.tgz"
exit $failed
