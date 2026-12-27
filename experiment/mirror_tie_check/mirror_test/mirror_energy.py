"""Mirror-pair symmetric energy fraction of a trained plain-LoRA adapter (sec 17.5 test (a)).

EQPA v2 generates the flat vector w = [A.flatten() (V x r, token rows), B.flatten() (r x H)]
in chunks of n_mlp values. Chunk i and its mirror ibar = 2^n - 1 - i (n = ceil(log2(#chunks)))
come out as z_i = E + O and z_ibar = E - O. For a target vector w we measure

    rho = sum ||(w_i + w_ibar)/2||^2 / (sum ||(w_i + w_ibar)/2||^2 + sum ||(w_i - w_ibar)/2||^2)

over all positions where both chunk i and chunk ibar hold real weights (positions whose partner
is truncated are free and are reported as frac_unpaired). rho = 1: pairs equal (s = 1 is ideal);
rho = 0: pairs opposite (s = 0 is ideal); rho = 0.5: no relation.

Variants:
  raw      : A, B as trained.
  svd      : gauge-fixed A = U sqrt(S), B = sqrt(S) V^T from Delta W = A B (removes the LoRA
             A M, M^-1 B freedom; column signs fixed so that each column of A has positive sum).
  shuffle  : raw, with token rows of A randomly permuted (mean +- std over --shuffles draws).
             If rho_raw ~ rho_shuffle, the token-id pairing itself carries no information.
CPU only, a few seconds per model.

usage: python mirror_energy.py --adapter <run>/adapter_final.pt --chunks 256,512,... --label gpt2
"""
import argparse, math
import numpy as np
import torch


def rho(w, c):
    L = w.size
    nb = math.ceil(L / c)
    n = max(1, math.ceil(math.log2(nb)))
    N = 2 ** n
    pad = np.zeros(nb * c, dtype=np.float64); pad[:L] = w
    real = np.zeros(nb * c, dtype=bool); real[:L] = True
    W = pad.reshape(nb, c); R = real.reshape(nb, c)
    es = ea = 0.0; paired = 0
    for i in range(N // 2):
        j = N - 1 - i
        if j >= nb:                      # partner chunk is truncated -> chunk i is unconstrained
            continue
        m = R[i] & R[j]
        s = (W[i, m] + W[j, m]) / 2; a = (W[i, m] - W[j, m]) / 2
        es += float(s @ s); ea += float(a @ a); paired += 2 * int(m.sum())
    return es / (es + ea), 1 - paired / L, n


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--adapter', required=True)
    p.add_argument('--chunks', required=True)
    p.add_argument('--label', default='')
    p.add_argument('--shuffles', type=int, default=5)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    ck = torch.load(a.adapter, map_location='cpu', weights_only=False)
    st = ck.get('lora', ck)
    A = st['A'].double().numpy(); B = st['B'].double().numpy()
    V, r = A.shape; H = B.shape[1]
    print(f'# {a.label}  A {A.shape}  B {B.shape}  rms(A) {A.std():.4g}  rms(B) {B.std():.4g}  '
          f'(init rms 0.01)  ||A||^2 share of ||w||^2 {np.sum(A*A)/(np.sum(A*A)+np.sum(B*B)):.3f}')
    # SVD of A B without forming the V x H matrix (gemma: 256000 x 2304 would need ~4.7 GB)
    Qa, Ra = np.linalg.qr(A); Qb, Rb = np.linalg.qr(B.T)
    u, S, vt = np.linalg.svd(Ra @ Rb.T)
    U = Qa @ u; Vt = (Qb @ vt.T).T
    sg = np.sign(U.sum(0)); sg[sg == 0] = 1
    As = U * sg * np.sqrt(S); Bs = (np.sqrt(S) * sg)[:, None] * Vt
    # softmax is invariant to adding the same value to every logit, so a component of A shared by all
    # token rows (A <- A + 1 mu^T) does not change the loss. 'centered' removes it (per-column mean).
    Ac = A - A.mean(0, keepdims=True)
    print(f'# common-mode share of ||A||^2: {1 - np.sum(Ac*Ac)/np.sum(A*A):.3f}')
    rng = np.random.default_rng(a.seed)
    print('label\tn_mlp\tqubits\tfrac_unpaired\trho_raw\trho_svd\trho_shuffle_mean\trho_shuffle_std'
          '\trho_centered\trho_centered_shuffle')
    for c in [int(x) for x in a.chunks.split(',')]:
        w = np.concatenate([A.ravel(), B.ravel()])
        r_raw, fu, n = rho(w, c)
        r_svd, _, _ = rho(np.concatenate([As.ravel(), Bs.ravel()]), c)
        sh = [rho(np.concatenate([A[rng.permutation(V)].ravel(), B.ravel()]), c)[0]
              for _ in range(a.shuffles)]
        r_c, _, _ = rho(np.concatenate([Ac.ravel(), B.ravel()]), c)
        shc = [rho(np.concatenate([Ac[rng.permutation(V)].ravel(), B.ravel()]), c)[0] for _ in range(5)]
        print(f'{a.label}\t{c}\t{n}\t{fu:.3f}\t{r_raw:.4f}\t{r_svd:.4f}\t{np.mean(sh):.4f}\t{np.std(sh):.4f}'
              f'\t{r_c:.4f}\t{np.mean(shc):.4f}', flush=True)


if __name__ == '__main__':
    main()
