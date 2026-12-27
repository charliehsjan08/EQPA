# s_probe: measure the gradients and Adam updates of the E / O branches during real training (follow-up to result.md sec 17.7)

GPT-2, n_mlp 2048, r 4, L 8, LR 1e-5 linear; each run is 3,000 smoke updates, logged every 100 steps.
6 runs: (s, qscale) = (0,0) (0.25,0) (0.75,0) (1,0) (0.25,1) (0.75,1). qscale = 1 means p_i is multiplied by 2ⁿ (for comparison only).
The only differences from sharing_sweep: the probe in src/train.py (EQPA_PROBE) and EQPA_QSCALE in qpa_src, both marked `s_probe edit`.

PC (cmd):
    cd /d "<repo>\experiment\eqpa_test"
    scp -P 2222 -r s_probe <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/
Nano4:
    cd ~/work/eqpa_test/s_probe/gpt2 && bash setup.sh && sbatch probe.sbatch
After about 25 minutes:
    cat ~/work/eqpa_test/s_probe/gpt2/logs/slurm_probe_*.log | tail -120
