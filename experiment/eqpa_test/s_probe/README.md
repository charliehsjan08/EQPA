# s_probe：量 E / O 兩支在真實 training 中的梯度與 Adam update（result.md sec 17.7 的後續）

GPT-2，n_mlp 2048，r 4，L 8，LR 1e-5 linear；每個 run 是 3,000 個 smoke update，每 100 步記錄一次。
6 runs：(s, qscale) = (0,0) (0.25,0) (0.75,0) (1,0) (0.25,1) (0.75,1)。qscale = 1 表示把 p_i 乘上 2ⁿ（只作比較）。
與 sharing_sweep 唯一的差別：src/train.py 的 probe（EQPA_PROBE）與 qpa_src 的 EQPA_QSCALE，兩處都標 `s_probe edit`。

PC（cmd）：
    cd /d "C:\Users\charl\OneDrive\Desktop\量子資訊與計算導論\final project\experiment\eqpa_test"
    scp -P 2222 -r s_probe <NANO4_USER>@nano4.nchc.org.tw:~/work/eqpa_test/
Nano4：
    cd ~/work/eqpa_test/s_probe/gpt2 && bash setup.sh && sbatch probe.sbatch
約 25 分鐘後：
    cat ~/work/eqpa_test/s_probe/gpt2/logs/slurm_probe_*.log | tail -120
