#!/usr/bin/env python3
"""Draw the QPA and EQPA circuits exactly as built for training (qpa_src/qiskit_circuits.py), with
Qiskit's own circuit drawer. One block (L = 1) is shown; training repeats the block L = 8 times.

    python tools/draw_qiskit_circuits.py --qubits 4 --blocks 1 --out figures
Writes qiskit_qpa_circuit.{png,pdf} and qiskit_eqpa_circuit.{png,pdf}, plus text versions.
Drawn with reverse_bits=True, so the top line is TorchQuantum wire 0 (Qiskit qubit n-1).
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'qpa_src'))
from qiskit_circuits import build_circuit  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--qubits', type=int, default=4)
p.add_argument('--blocks', type=int, default=1)
p.add_argument('--out', type=Path, default=Path('figures'))
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
for ansatz, name in (('RY_CNOT', 'qiskit_qpa_circuit'), ('E1', 'qiskit_eqpa_circuit')):
    qc, _ = build_circuit(ansatz, a.qubits, a.blocks, measure=False)
    qc.remove_final_measurements()
    qc.data = [inst for inst in qc.data if inst.operation.name != 'save_probabilities']
    qc.measure_all()
    (a.out / (name + '.txt')).write_text(str(qc.draw(output='text', fold=-1, reverse_bits=True)) + '\n', encoding='utf-8')
    fig = qc.draw(output='mpl', fold=-1, style='bw', reverse_bits=True)
    for ext in ('png', 'pdf'):
        fig.savefig(a.out / '{}.{}'.format(name, ext), bbox_inches='tight', dpi=200)
    print(name, '->', a.out)
