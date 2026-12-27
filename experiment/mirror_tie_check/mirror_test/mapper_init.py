"""Init-time scale of the even (E) and odd (O) outputs of the EQPA v2 sharing mapper vs s (sec 17.6).

Copies SharingMappingModel + fc1 readout from qpa_src/eqpa_v2_lora.py (pure torch, no circuit):
q_i is drawn as a random probability vector. For each s and n it reports, averaged over seeds,
||E||_F and ||O||_F over all chunks, and the norms of the gradients dL/dE-branch / dL/dO-branch
parameters for a random target (one step of the same quadratic loss). CPU, seconds.
usage: python mapper_init.py --qubits 7,10 --chunk 2048
"""
import argparse, math
import torch, torch.nn as nn, torch.nn.functional as F


def split(width, s):
    e = int(math.floor(width * s + 0.5))
    if 0 < s < 1:
        e = min(width - 1, max(1, e))
    return e, width - e


class SL(nn.Module):
    def __init__(self, i, o):
        super().__init__(); self.ie = i[0]
        self.even = nn.Linear(i[0], o[0]) if o[0] else None
        self.odd = nn.Linear(i[1], o[1], bias=False) if o[1] else None
    def forward(self, x):
        e = self.even(x[..., :self.ie]) if self.even is not None else x.new_empty(x.shape[:-1] + (0,))
        o = self.odd(x[..., self.ie:]) if self.odd is not None else x.new_empty(x.shape[:-1] + (0,))
        return torch.cat((e, o), -1)


class Mapper(nn.Module):
    def __init__(self, n, s, hidden=(32, 64, 128, 128, 64, 32), out=32):
        super().__init__()
        w = list(hidden) + [out]; sp = [split(x, s) for x in w]
        self.layers = nn.ModuleList([SL((n, n), sp[0])] + [SL(sp[k], sp[k + 1]) for k in range(len(w) - 1)])
        self.oe = sp[-1][0]
    def forward(self, bits, q):
        x = torch.cat((torch.cat((q, bits[:, :-1] * bits[:, 1:]), -1), q * bits), -1)
        for l in self.layers:
            x = l(x)
        return x


def run(n, s, chunk, seed):
    torch.manual_seed(seed)
    m = Mapper(n, s); fc1 = nn.Linear(32, chunk)
    cnt = 2 ** (n - 1); idx = torch.arange(cnt)
    bits = ((idx[:, None] & (1 << torch.arange(n))) > 0).float() * 2 - 1
    p = torch.rand(2 ** n); p = p / p.sum(); q = p[:cnt, None]
    h = m(bits, q); ew = m.oe
    E = F.linear(h[:, :ew], fc1.weight[:, :ew], fc1.bias) if s > 0 else torch.zeros(cnt, chunk)
    O = F.linear(h[:, ew:], fc1.weight[:, ew:]) if s < 1 else torch.zeros(cnt, chunk)
    target = torch.randn(2 * cnt, chunk) * 1e-2
    z = torch.cat((E + O, (E - O).flip(0)), 0)
    ((z - target) ** 2).mean().backward()
    ge = sum((x.grad ** 2).sum() for l in m.layers if l.even is not None for x in l.even.parameters()) ** .5
    go = sum((x.grad ** 2).sum() for l in m.layers if l.odd is not None for x in l.odd.parameters()) ** .5
    return E.norm().item(), O.norm().item(), float(ge), float(go)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--qubits', default='7'); a.add_argument('--chunk', type=int, default=2048)
    a.add_argument('--seeds', type=int, default=5); a = a.parse_args()
    print('n\ts\t|E|\t|O|\t|O|/|E|\tgrad_E\tgrad_O')
    for n in [int(x) for x in a.qubits.split(',')]:
        for s in (0, 0.25, 0.5, 0.67, 0.75, 1):
            r = [run(n, s, a.chunk, k) for k in range(a.seeds)]
            e, o, ge, go = [sum(x[j] for x in r) / len(r) for j in range(4)]
            print(f'{n}\t{s}\t{e:.3e}\t{o:.3e}\t{(o / e if e else float("inf")):.3g}\t{ge:.3e}\t{go:.3e}', flush=True)
