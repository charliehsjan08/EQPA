"""GPT-2 and Gemma 2 adapters for LoRA, QPA, and E1 EQPA.

Sources: the plain-LoRA head in train_GPT2.py, the QPA implementation in
qpa_lora.py, and the E1 circuit in eqpa_lora.py / qpa_derivation_slides.pdf.

Each wrapper takes an already-loaded GPT2LMHeadModel or Gemma2ForCausalLM.
The original wrappers replace its lm_head in place. Load a fresh base model
for each experiment.
The backbone is frozen, and model.adapter exposes the trainable matrices or
hypernetwork.
The wrappers accept input_ids, attention_mask, and labels and return the
original model output, including its loss when labels are passed.

Python 3.9. PyTorch is required for all three methods. TorchQuantum is
required when constructing QPA or EQPA. Move the wrapper to your chosen
device with model.to(device).

    plain = LoRAGPT2(base, rank=4, alpha=8, dropout=0.05)
    qpa = QPA_LoRAGPT2(base, 1, 4, 2048, 8, temperature=0.1)
    eqpa = EQPA_LoRAGPT2(base, 1, 4, 2048, 8, sharing=0.5)

    gemma_plain = LoRAGemma2(gemma_base)
    gemma_qpa = QPA_LoRAGemma2(gemma_base, 1, 4, 8192, 8, temperature=0.1)
    gemma_eqpa = EQPA_LoRAGemma2(gemma_base, 1, 4, 8192, 8, sharing=0.5)

Gemma 2 2B block wrappers instead adapt Q, K, V, O, gate, up, and down
in every decoder block. Each wrapper takes a fresh base loaded from
google/gemma-2-2b and a preset ("cpt" or "ift"):

    gemma_plain_blocks = LoRAGemma2Blocks(gemma_base, preset="cpt")
    gemma_qpa_blocks = QPA_LoRAGemma2Blocks(gemma_base, preset="cpt")
    gemma_eqpa_blocks = EQPA_LoRAGemma2Blocks(gemma_base, preset="ift")

These examples are independent. For block wrappers, model.adapter contains
the trainable adapter modules keyed by block index and projection name.
For QPA/EQPA block wrappers, batched_circuits=True runs circuits of the same
width together during training. circuit_batch_blocks sets the number of
consecutive decoder blocks per batch (default: one). Batch rows retain their
original gate parameters and projection mapping.
New CPT/IFT QPA/EQPA block adapters start from independent randn * 0.01 LoRA
factors, then learn a hypernetwork correction relative to its initial output.
The Gaussian factors and the initial hypernetwork reference are frozen buffers.
In EQPA, the even/odd sharing applies to the correction. The independent
initial factors need not obey the mirror relations of the generated correction.

QPA and EQPA temperature T defaults to 0.0. During training, before the original probability
preprocessing, use p_tilde = p / (1 + T) + T / (1 + T) * softmax(z / (1 + T)),
with independent standard-normal z resampled on every training forward.
Checkpoint snapshots copy the latest generated A/B, including training noise.
Classical evaluation reuses those fixed matrices without sampling new noise.
T=0 reproduces the original probabilities without drawing noise. During training, as T tends
to infinity, the full 2**N-outcome distribution tends to 1 / 2**N.
Temperature is saved in the adapter state_dict. Earlier checkpoints retain
the temperature specified at construction (0.0 by default).

EQPA sharing defaults to 1.0 and is the fraction of even/shared channels in
each mapping layer (0.0: odd channels only; 1.0: even channels only). Interior
values keep at least one channel per group. Each branch has N inputs for N
qubits: even features [q, b1*b2, ..., b_(N-1)*b_N], and odd features q * bits,
where q is the processed quantum probability and bits are signed index bits.
The even bond features are invariant under global bit complementation; the
odd features reverse sign. External inputs, hidden/output widths, and the
quantum circuit are unchanged. Only one representative per complementary pair enters
the MLP. Its learned readouts produce O/-O at sharing=0.0, E/E at sharing=1.0,
and E+O/E-O otherwise, in the original index order. Quantum probability
conditions both branches: the odd input features are probability times signed
index bits; O itself is the learned odd readout. No random bit permutation is
used in this path. Pure odd outputs are not mean-centered after cropping,
which would add an even offset. sharing=None retains the original
dense mapper for older checkpoints or temperature-only runs. Sharing and
nonzero temperature cannot be combined.
"""

from functools import partial
from contextlib import contextmanager
import math
import random
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

__all__ = [
    "LoRAGPT2", "QPA_LoRAGPT2", "EQPA_LoRAGPT2",
    "LoRAGemma2", "QPA_LoRAGemma2", "EQPA_LoRAGemma2",
    "LoRAGemma2Blocks", "QPA_LoRAGemma2Blocks", "EQPA_LoRAGemma2Blocks",
]


# Block 1. Keep the plain LoRA head from train_GPT2.py.
def _initial_lora_factors(out_features, in_features, rank):
    return torch.randn(out_features, rank) * 0.01, torch.randn(rank, in_features) * 0.01


class LoRAHead(nn.Module):
    def __init__(self, original_layer, rank, alpha, dropout=0.05):
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive.")
        self.original_layer = original_layer
        self.rank = rank
        self.alpha = alpha
        self.dropout = nn.Dropout(p=dropout)
        vocab_size, hidden_size = original_layer.weight.shape
        a, b = _initial_lora_factors(vocab_size, hidden_size, rank)
        self.lora = nn.ParameterDict({
            "A": nn.Parameter(a),
            "B": nn.Parameter(b),
        })
        self.lora.to(device=original_layer.weight.device)

    def forward(self, inputs):
        batch_size, seq_length, hidden_size = inputs.shape
        flattened = self.dropout(inputs).reshape(-1, hidden_size)
        a, b = self.lora["A"], self.lora["B"]
        delta = ((flattened @ b.t()) @ a.t()) * (self.alpha / self.rank)
        return self.original_layer(inputs) + delta.reshape(batch_size, seq_length, a.shape[0])


# Block 1a. Materialize checkpoint adapters once and evaluate with classical factors.
def load_materialized_lora(head, state):
    """Restore optional CPU factors without changing trainable parameter state."""
    if state is None:
        head._materialized_lora = None
        return
    rank = getattr(head, "r", getattr(head, "rank", None))
    vocab_size, hidden_size = head.original_layer.weight.shape
    expected = {"A": (vocab_size, rank), "B": (rank, hidden_size)}
    factors = {}
    for name, shape in expected.items():
        value = state.get(name)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise ValueError("Invalid materialized LoRA {}: expected shape {}.".format(name, shape))
        if not torch.isfinite(value).all().item():
            raise ValueError("Materialized LoRA {} contains non-finite values.".format(name))
        factors[name] = value.detach().to(device="cpu", dtype=torch.float32).clone()
    head._materialized_lora = factors


def materialize_lora(head, *, allow_generate=True):
    """Copy the latest actual A/B; optionally generate missing legacy factors once."""
    if isinstance(head, MaterializedLoRAHead):
        return {"A": head.A.detach().cpu().clone(), "B": head.B.detach().cpu().clone()}
    if hasattr(head, "lora"):
        return {name: head.lora[name].detach().cpu().clone() for name in ("A", "B")}
    cached = getattr(head, "_materialized_lora", None)
    if cached is not None:
        return cached
    if hasattr(head, "generated_weights_A") and hasattr(head, "generated_weights_B"):
        # These are the exact factors used by the last forward, including its noise.
        # Do not rerun the generator after the optimizer update or resample anything.
        load_materialized_lora(head, {
            "A": head.generated_weights_A,
            "B": head.generated_weights_B,
        })
        return head._materialized_lora
    if not allow_generate:
        # No forward has produced factors yet (e.g. an interruption before update 1).
        return None

    network = head.grand_hypernetwork
    modes = [(module, module.training) for module in network.modules()]
    python_rng = random.getstate()
    devices = sorted({parameter.device.index for parameter in network.parameters()
                      if parameter.device.type == "cuda"})
    try:
        # Only legacy evaluation may need generation; checkpoint saves never do.
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            network.eval()
            vocab_size, hidden_size = head.original_layer.weight.shape
            a_size = vocab_size * head.r
            n_weights = a_size + head.r * hidden_size
            weights = torch.cat([subnetwork() for subnetwork in network], dim=0).view(-1)[:n_weights]
            load_materialized_lora(head, {
                "A": weights[:a_size].reshape(vocab_size, head.r),
                "B": weights[a_size:].reshape(head.r, hidden_size),
            })
    finally:
        random.setstate(python_rng)
        for module, training in modes:
            module.training = training
    return head._materialized_lora


class MaterializedLoRAHead(nn.Module):
    """Classical inference head: no circuit, mapping network, or random features."""

    def __init__(self, original_layer, factors, alpha, *, device=None):
        super().__init__()
        self.original_layer = original_layer
        self.alpha = alpha
        self.rank = factors["B"].shape[0]
        device = original_layer.weight.device if device is None else device
        self.register_buffer("A", factors["A"].detach().to(device).clone())
        self.register_buffer("B", factors["B"].detach().to(device).clone())
        self.requires_grad_(False)

    @property
    def weight(self):
        return self.original_layer.weight

    def forward(self, inputs):
        if (inputs.dtype in (torch.bfloat16, torch.float16)
                and not torch.is_autocast_enabled(inputs.device.type)):
            with torch.autocast(device_type=inputs.device.type, dtype=inputs.dtype):
                return self._forward(inputs)
        return self._forward(inputs)

    def _forward(self, inputs):
        delta = (inputs @ self.B.t()) @ self.A.t()
        return self.original_layer(inputs) + delta * (self.alpha / self.rank)


def _lora_targets(base, target_module):
    if target_module == "lm_head":
        return {"lm_head": (base, "lm_head")}
    if target_module == "transformer_blocks":
        return {
            "model.layers.{}.{}.{}".format(index, group, name): (getattr(block, group), name)
            for index, block in enumerate(base.model.layers)
            for group, name, _ in _GEMMA2_2B_PROJECTIONS
        }
    raise ValueError("Unsupported adapter target {!r}.".format(target_module))


def materialize_adapter_factors(base, target_module):
    """Save the latest factors using the original head format or projection paths."""
    if target_module == "lm_head":
        return materialize_lora(base.lm_head, allow_generate=False)
    snapshots = {
        path: materialize_lora(getattr(parent, name), allow_generate=False)
        for path, (parent, name) in _lora_targets(base, target_module).items()
    }
    return snapshots if any(value is not None for value in snapshots.values()) else None


def load_adapter_factors(base, target_module, state):
    """Restore adapter snapshots without affecting the underlying training parameters."""
    if target_module == "lm_head":
        load_materialized_lora(base.lm_head, state)
        return
    targets = _lora_targets(base, target_module)
    if state is not None and set(state) != set(targets):
        raise ValueError("Checkpoint factors do not match the Gemma 2 block projections.")
    for path, (parent, name) in targets.items():
        load_materialized_lora(getattr(parent, name), None if state is None else state[path])


@contextmanager
def classical_lora_evaluation(base, target_module="lm_head"):
    """Temporarily evaluate the selected adapters using their fixed factors."""
    installed = []
    try:
        for parent, name in _lora_targets(base, target_module).values():
            layer = getattr(parent, name)
            if isinstance(layer, MaterializedLoRAHead):
                continue
            if not hasattr(layer, "original_layer"):
                if target_module == "lm_head":
                    continue
                raise RuntimeError("Missing Gemma 2 block adapter at {}.".format(name))
            factors = materialize_lora(layer)
            # Streamed base projections can keep their weights in pinned RAM.
            # Place factors with the trainable adapter, not the frozen weight.
            device = None
            if target_module == "transformer_blocks":
                trainable = layer.lora if hasattr(layer, "lora") else layer.grand_hypernetwork
                device = next(trainable.parameters()).device
            fixed = MaterializedLoRAHead(layer.original_layer, factors, layer.alpha,
                                         device=device).eval()
            setattr(parent, name, fixed)
            installed.append((parent, name, layer))
        yield
    finally:
        for parent, name, layer in reversed(installed):
            setattr(parent, name, layer)


# Block 2. Preserve QPA's basis features and probability preprocessing.
def generate_qubit_states_torch(n_qubit, num_vectors):
    total_combinations = 2 ** n_qubit
    if num_vectors > total_combinations:
        raise ValueError("Too many unique basis vectors for this qubit count.")

    # The released QPA and EQPA implementations resample these features each forward.
    random_indices = random.sample(range(total_combinations), num_vectors)
    random_indices = torch.tensor(random_indices, dtype=torch.int64).unsqueeze(1)
    bit_masks = 1 << torch.arange(n_qubit, dtype=torch.int64)
    return ((random_indices.unsqueeze(2) & bit_masks) > 0).float() * 2 - 1


def _process_probabilities(qdev, n_wires, *, temperature=0.0, training=True):
    state_mag = qdev.get_states_1d().abs()[0]
    x = state_mag.abs().square().reshape(2 ** n_wires, 1)
    if training and temperature > 0.0:
        # Mix raw probabilities over all outcomes before scaling, centering, or slicing.
        # Inverse temperature also handles T=+inf without an inf/inf division.
        probability_weight = 1.0 / (1.0 + temperature)
        noise_probs = torch.softmax(torch.randn_like(x) * probability_weight, dim=0)
        x = probability_weight * x + (1.0 - probability_weight) * noise_probs
    return _center_probabilities(x, n_wires)


def _center_probabilities(x, n_wires):
    easy_scale_coeff = 2 ** (n_wires - 1)
    gamma, beta, alpha = 0.1, 0.60, 0.15
    x = (beta * torch.tanh(gamma * easy_scale_coeff * x)) ** alpha
    mean = x.mean() if x.ndim == 2 else x.mean(dim=-2, keepdim=True)
    return x - mean


# Block 3. Preserve the authors' QPA circuit: |0>, then RY and a CNOT ladder.
class _TemperatureCircuit(nn.Module):
    """Store a non-trainable temperature and keep older checkpoints loadable."""

    def __init__(self, *, temperature=0.0):
        super().__init__()
        self.register_buffer("_temperature", torch.tensor(0.0, dtype=torch.float64))
        self.temperature = temperature

    @property
    def temperature(self):
        return self._temperature_value

    @temperature.setter
    def temperature(self, value):
        value = float(value)
        if math.isnan(value) or value < 0.0:
            raise ValueError("Temperature must be nonnegative, including +inf.")
        self._temperature.fill_(value)
        # Read configuration only when it changes, never during a forward.
        self._temperature_value = self._temperature.item()

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # Keep the CPU value consistent after device or dtype conversions.
        self._temperature_value = self._temperature.item()
        return self

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # Older adapter checkpoints have no temperature buffer.
        state_dict.setdefault(prefix + "_temperature", self._temperature.detach().clone())
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._temperature_value = self._temperature.item()


class QLayer(_TemperatureCircuit):
    def __init__(self, n_blocks, n_qubits_, *, temperature=0.0):
        super().__init__(temperature=temperature)
        import torchquantum as tq

        self.n_wires = n_qubits_
        self.n_blocks = n_blocks
        self.ry_layers = tq.QuantumModuleList()
        self.cnot_layers = tq.QuantumModuleList()

        for _ in range(self.n_blocks):
            self.ry_layers.append(
                tq.Op1QAllLayer(
                    op=tq.RY,
                    n_wires=self.n_wires,
                    has_params=True,
                    trainable=True,
                )
            )
            self.cnot_layers.append(
                tq.Op2QAllLayer(
                    op=tq.CNOT,
                    n_wires=self.n_wires,
                    has_params=False,
                    trainable=False,
                    circular=False,
                )
            )

    def forward(self):
        import torchquantum as tq

        qdev = tq.QuantumDevice(
            n_wires=self.n_wires, bsz=1, device=next(self.parameters()).device
        )
        for k in range(self.n_blocks):
            self.ry_layers[k](qdev)
            self.cnot_layers[k](qdev)
        return _process_probabilities(
            qdev, self.n_wires, temperature=self.temperature, training=self.training
        )


# Block 4. Preserve the supplied E1 circuit: |+>, then open-chain RZZ and RX.
class EQLayer(_TemperatureCircuit):
    ansatz = "E1"
    init_state = "plus"  # Set to "zero" for the supplied E1-prime option.

    def __init__(self, n_blocks, n_qubits_, *, temperature=0.0):
        super().__init__(temperature=temperature)
        import torchquantum as tq

        self.n_wires = n_qubits_
        self.n_blocks = n_blocks
        self.rzz_layers = tq.QuantumModuleList()
        self.rx_layers = tq.QuantumModuleList()

        for _ in range(self.n_blocks):
            self.rzz_layers.append(
                tq.Op2QAllLayer(
                    op=tq.RZZ,
                    n_wires=self.n_wires,
                    has_params=True,
                    trainable=True,
                    circular=False,
                )
            )
            self.rx_layers.append(
                tq.Op1QAllLayer(
                    op=tq.RX,
                    n_wires=self.n_wires,
                    has_params=True,
                    trainable=True,
                )
            )
        self.expected_n_params = self.n_blocks * (2 * self.n_wires - 1)

    def forward(self):
        import torchquantum as tq
        import torchquantum.functional as tqf

        qdev = tq.QuantumDevice(
            n_wires=self.n_wires, bsz=1, device=next(self.parameters()).device
        )
        if self.init_state == "plus":
            for wire in range(self.n_wires):
                tqf.hadamard(qdev, wires=wire)
        for k in range(self.n_blocks):
            self.rzz_layers[k](qdev)
            self.rx_layers[k](qdev)
        return _process_probabilities(
            qdev, self.n_wires, temperature=self.temperature, training=self.training
        )


class _BatchedCircuit(nn.Module):
    """Evaluate equal-width QPA or EQPA circuits as independent statevectors."""

    def __init__(self, n_wires, depth, eqpa):
        super().__init__()
        self.n_wires = n_wires
        self.depth = depth
        self.eqpa = eqpa
        self.left_wires = n_wires // 2
        self._rotation_constants("left", self.left_wires)
        self._rotation_constants("right", n_wires - self.left_wires)

        basis = torch.arange(2 ** n_wires)
        if eqpa:
            # RZZ gates commute. Accumulate their eigenphases in one product.
            bits = (basis[:, None] >> torch.arange(n_wires - 1, -1, -1)) & 1
            zz = 1 - 2 * (bits[:, :-1] ^ bits[:, 1:])
            self.register_buffer("zz_signs", zz.to(torch.float32), persistent=False)
        else:
            # A ladder of CNOTs is one permutation. Gather using its inverse.
            inverse = basis.clone()
            # Invert the most-significant-first ladder in reverse gate order.
            for shift in range(1, n_wires):
                inverse ^= ((inverse >> shift) & 1) << (shift - 1)
            self.register_buffer("cnot_inverse", inverse, persistent=False)

    def _rotation_constants(self, name, n_wires):
        bits = (torch.arange(2 ** n_wires)[:, None] >> torch.arange(n_wires - 1, -1, -1)) & 1
        flips = bits[:, None, :] != bits[None, :, :]
        self.register_buffer(name + "_flips", flips, persistent=False)
        if self.eqpa:
            # Each flipped qubit contributes -i to an RX matrix element.
            phase_table = torch.tensor([1, -1j, -1, 1j], dtype=torch.complex64)
            phase = phase_table[flips.sum(dim=-1) % 4]
            self.register_buffer(name + "_phase", phase, persistent=False)
        else:
            # In RY the (row=0, column=1) element has a minus sign.
            self.register_buffer(name + "_sign", 2 * bits[:, None, :] - 1, persistent=False)

    def _rotation(self, half_angles, name):
        cosine = half_angles.cos()[..., None, None, :]
        sine = half_angles.sin()[..., None, None, :]
        if not self.eqpa:
            sine = sine * getattr(self, name + "_sign")
        factors = torch.where(getattr(self, name + "_flips"), sine, cosine).prod(dim=-1)
        if self.eqpa:
            factors = factors * getattr(self, name + "_phase")
        return factors

    def _angles(self, gates, batch_size, n_gates):
        # Read the current Parameters from cached gate modules after any device move.
        return torch.stack([gate.params for gate in gates]).reshape(
            batch_size, self.depth, n_gates
        ).transpose(0, 1)

    def forward(self, rotations, phase_gates, batch_size):
        rotations = self._angles(rotations, batch_size, self.n_wires)
        with torch.autocast(device_type=rotations.device.type, enabled=False):
            half_angles = rotations.float() * 0.5
            left = self._rotation(half_angles[..., :self.left_wires], "left")
            right = self._rotation(half_angles[..., self.left_wires:], "right")
            state_shape = (batch_size, left.shape[-1], right.shape[-1])
            if self.eqpa:
                angles = self._angles(phase_gates, batch_size, self.n_wires - 1).float()
                phases = -0.5 * (angles @ self.zz_signs.to(dtype=angles.dtype).T)
                diagonal = torch.polar(torch.ones_like(phases), phases).view(-1, *state_shape)
                state = left.new_full(state_shape, 2 ** (-self.n_wires / 2))
            else:
                state = left.new_zeros(state_shape)
                state[:, 0, 0] = 1

            for depth in range(self.depth):
                if self.eqpa:
                    state = state * diagonal[depth]
                state = left[depth].bmm(state).bmm(right[depth].transpose(-1, -2))
                if not self.eqpa:
                    state = state.flatten(1).index_select(-1, self.cnot_inverse).reshape(state_shape)
            probabilities = state.reshape(batch_size, -1, 1).abs().square()
            return _center_probabilities(probabilities, self.n_wires)


def _circuit_gates(circuits, layer_name):
    return tuple(gate for circuit in circuits
                 for layer in getattr(circuit, layer_name) for gate in layer.ops_all)


# Block 5. Keep QPA's original mapper and EQPA's separate even/odd mapper.
class MappingModel(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size):
        super().__init__()
        self.input_layer = nn.Linear(input_size, hidden_sizes[0])
        self.hidden_layers = nn.ModuleList([
            nn.Linear(hidden_sizes[i], hidden_sizes[i + 1])
            for i in range(len(hidden_sizes) - 1)
        ])
        self.output_layer = nn.Linear(hidden_sizes[-1], output_size)

    def forward(self, X):
        X = X.type_as(self.input_layer.weight)
        X = self.input_layer(X)
        for hidden in self.hidden_layers:
            X = hidden(X)
        return self.output_layer(X)


def _validate_sharing(sharing, temperature=0.0):
    if sharing is None:
        return None
    sharing = float(sharing)
    if not math.isfinite(sharing) or not 0.0 <= sharing <= 1.0:
        raise ValueError("sharing must be finite and between 0.0 and 1.0.")
    if float(temperature) != 0.0:
        raise ValueError("EQPA sharing and nonzero temperature cannot be combined.")
    return sharing


def _sharing_split(width, sharing):
    even = int(math.floor(width * sharing + 0.5))
    if 0.0 < sharing < 1.0:
        even = min(width - 1, max(1, even))
    return even, width - even


class _SharingLinear(nn.Module):
    """Allocate only even-to-even and odd-to-odd trainable connections."""

    def __init__(self, input_split, output_split):
        super().__init__()
        self.input_even, self.input_odd = input_split
        self.output_even, self.output_odd = output_split
        self.even = nn.Linear(self.input_even, self.output_even) if self.output_even else None
        self.odd = nn.Linear(self.input_odd, self.output_odd, bias=False) if self.output_odd else None

    def forward(self, inputs):
        even = (self.even(inputs[..., :self.input_even]) if self.even is not None
                else inputs.new_empty(inputs.shape[:-1] + (0,)))
        odd = (self.odd(inputs[..., self.input_even:]) if self.odd is not None
               else inputs.new_empty(inputs.shape[:-1] + (0,)))
        return torch.cat((even, odd), dim=-1)


class SharingMappingModel(nn.Module):
    """EQPA mapper: N bond/probability inputs and N probability-weighted bits."""

    def __init__(self, input_size, hidden_sizes, output_size, sharing):
        super().__init__()
        self.sharing = _validate_sharing(sharing)
        widths = list(hidden_sizes) + [output_size]
        self.splits = [_sharing_split(width, self.sharing) for width in widths]
        # External input remains [N signed index bits, processed probability q].
        # Even inputs are [q, b1*b2, ..., b_(N-1)*b_N]: the open-chain bonds
        # survive global bit complementation. Odd inputs q * bits reverse sign
        # because complementary probabilities coincide. Each branch has N inputs.
        n_qubits = input_size - 1
        input_split = (n_qubits, n_qubits)
        self.input_layer = _SharingLinear(input_split, self.splits[0])
        self.hidden_layers = nn.ModuleList([
            _SharingLinear(self.splits[i], self.splits[i + 1])
            for i in range(len(hidden_sizes) - 1)
        ])
        self.output_layer = _SharingLinear(self.splits[-2], self.splits[-1])
        self.output_even = self.splits[-1][0]

    def forward(self, inputs):
        inputs = inputs.type_as(next(self.parameters()))
        probability = inputs[..., -1:]
        bits = inputs[..., :-1]
        bonds = bits[..., :-1] * bits[..., 1:]
        even_inputs = torch.cat((probability, bonds), dim=-1)
        odd_inputs = probability * bits
        values = torch.cat((even_inputs, odd_inputs), dim=-1)
        values = self.input_layer(values)
        for layer in self.hidden_layers:
            values = layer(values)
        return self.output_layer(values)


def _run_mapping_layer(layer, inputs):
    if torch.is_grad_enabled():
        return checkpoint(layer, inputs, use_reentrant=True)
    return layer(inputs)


class QT_HyperNet(nn.Module):
    def __init__(
        self, vocab_size, hidden_size, n_sub_hypernetwork, chunk_size, qnn_depth,
        *, circuit_cls=QLayer, sharing=None
    ):
        super().__init__()
        if min(vocab_size, hidden_size, n_sub_hypernetwork, chunk_size, qnn_depth) < 1:
            raise ValueError("Hypernetwork sizes and circuit depth must be positive.")
        self.n_sub_hypernetwork = n_sub_hypernetwork
        self.weight_length = math.ceil(vocab_size * hidden_size / n_sub_hypernetwork)
        self.out_dim_MPS = 32
        self.out_dim_MLP = chunk_size
        self.batch_size = math.ceil(self.weight_length / self.out_dim_MLP)
        self.dropout = nn.Dropout(p=0.0)
        self.n_qubit_qt = math.ceil(math.log2(self.batch_size))
        self.n_qubit = self.n_qubit_qt
        self.q_depth = qnn_depth
        if self.n_qubit == 0:
            raise ValueError("The circuit needs at least two chunks. Lower chunk_size.")
        self.QuantumNN = circuit_cls(self.q_depth, self.n_qubit_qt)
        self.sharing = _validate_sharing(sharing, getattr(self.QuantumNN, "temperature", 0.0))
        if self.sharing is not None and (
            not isinstance(self.QuantumNN, EQLayer)
            or self.QuantumNN.init_state != "plus"
        ):
            raise ValueError("EQPA sharing requires the complementary-pair symmetry of the plus-initialized E1 circuit.")

        mapping_args = (self.n_qubit + 1, [32, 64, 128, 128, 64, 32], self.out_dim_MPS)
        self.MappingNetwork = (MappingModel(*mapping_args) if self.sharing is None
                               else SharingMappingModel(*mapping_args, sharing=self.sharing))
        self.fc1 = nn.Linear(self.out_dim_MPS, self.out_dim_MLP)
        if self.sharing == 0.0:
            # Retain the state_dict key for existing checkpoints, but a pure
            # odd readout has no trainable even bias.
            self.fc1.bias.requires_grad_(False)

    def _dense_readout(self):
        # The QPA mapper/readout is affine (hypernetwork dropout is zero).
        # Compose it so the reference can use the current sampled index bits
        # without retaining a copy of the mapper or rerunning the circuit.
        mapping = self.MappingNetwork
        weight, bias = mapping.input_layer.weight, mapping.input_layer.bias
        for layer in (*mapping.hidden_layers, mapping.output_layer, self.fc1):
            weight = layer.weight @ weight
            bias = layer(bias)
        return weight, bias

    @torch.no_grad()
    def initialize_lora_factors(self, a, b):
        device = self.fc1.weight.device
        with torch.autocast(device_type=device.type, enabled=False):
            if self.sharing is None:
                weight, bias = self._dense_readout()
                self.register_buffer("initial_readout_weight", weight.detach())
                self.register_buffer("initial_readout_bias", bias.detach())
                probs = self.QuantumNN().flatten()[:self.batch_size].reshape(self.batch_size, 1, 1)
                self.register_buffer("initial_probabilities", probs.detach().clone())
            else:
                # The EQPA sharing path uses deterministic complementary representatives.
                self.register_buffer("initial_generated_weights", self._generate_weights().detach())
            self.register_buffer("initial_lora_weights", torch.cat((a.flatten(), b.flatten())).to(device))

    def forward(self):
        if not hasattr(self, "initial_lora_weights"):
            return self._generate_weights()
        # Match the precision of the frozen reference during mixed-precision training.
        with torch.autocast(device_type=self.fc1.weight.device.type, enabled=False):
            correction = self._generate_weights()
            if self.sharing is not None:
                correction = correction - self.initial_generated_weights
            return self.initial_lora_weights + correction

    def _generate_weights(self):
        if self.sharing is not None and getattr(self.QuantumNN, "temperature", 0.0) != 0.0:
            raise ValueError("EQPA sharing and nonzero temperature cannot be combined.")
        prepared = self.__dict__.pop("_batched_probabilities", None)
        probs = (self.QuantumNN() if prepared is None else prepared).flatten()
        if self.sharing is not None:
            values = self._shared_values(probs)
        else:
            probs = probs[:self.batch_size].reshape(self.batch_size, 1, 1)
            qubit_states = generate_qubit_states_torch(self.n_qubit, self.batch_size)
            bits = qubit_states.to(probs.device)
            batch_data = torch.cat((bits, probs), dim=2)

            if hasattr(self, "initial_readout_weight"):
                values = F.linear(batch_data, *self._dense_readout())
                reference_inputs = torch.cat((bits, self.initial_probabilities), dim=2)
                values = values - F.linear(reference_inputs, self.initial_readout_weight,
                                           self.initial_readout_bias)
            else:
                if torch.is_grad_enabled():
                    batch_data.requires_grad_()
                values = _run_mapping_layer(self.MappingNetwork, batch_data)
                values = _run_mapping_layer(self.dropout, values)
                values = _run_mapping_layer(self.fc1, values)

        values = values.reshape(-1)[:self.weight_length]
        if self.sharing != 0.0:
            values = values - values.mean()
        return values

    def _shared_values(self, probs):
        # Complement partners are i and 2**N-1-i. Representatives are the
        # first half; use actual index bits so the partner's bits negate them.
        count = 2 ** (self.n_qubit - 1)
        indices = torch.arange(count, dtype=torch.int64, device=probs.device)
        masks = 1 << torch.arange(self.n_qubit, dtype=torch.int64, device=probs.device)
        bits = ((indices[:, None] & masks) > 0).to(probs.dtype) * 2 - 1
        inputs = torch.cat((bits, probs[:count, None]), dim=-1).unsqueeze(1)
        if torch.is_grad_enabled():
            inputs.requires_grad_()
        hidden = _run_mapping_layer(self.MappingNetwork, inputs)
        hidden = _run_mapping_layer(self.dropout, hidden)
        even_width = self.MappingNetwork.output_even
        even = None if self.sharing == 0.0 else _run_mapping_layer(
            lambda x: F.linear(x, self.fc1.weight[:, :even_width], self.fc1.bias),
            hidden[..., :even_width],
        )
        odd = None if self.sharing == 1.0 else _run_mapping_layer(
            lambda x: F.linear(x, self.fc1.weight[:, even_width:], None),
            hidden[..., even_width:],
        )
        # Readout bias belongs only to E and is excluded at sharing=0.0.
        if self.sharing == 0.0:
            z_i, z_bar_i = odd, -odd
        elif self.sharing == 1.0:
            z_i, z_bar_i = even, even
        else:
            z_i, z_bar_i = even + odd, even - odd
        # Reverse partner rows to restore the original full-index chunk order.
        return torch.cat((z_i, z_bar_i.flip(0)), dim=0)[:self.batch_size]


# Block 6. Put the generated factors into the original LoRA head calculation.
class QPA_LoRALayer(nn.Module):
    def __init__(
        self, original_layer, r, alpha, n_sub_hypernetwork, chunk_size, qnn_depth,
        *, circuit_cls=QLayer, dropout=0.05, sharing=None
    ):
        super().__init__()
        if r < 1 or n_sub_hypernetwork < 1:
            raise ValueError("LoRA rank and the number of sub-hypernetworks must be positive.")
        self.original_layer = original_layer
        self.r = r
        self.alpha = alpha
        self.dropout = nn.Dropout(p=dropout)
        self.dtype = torch.float32

        vocab_size, hidden_size = original_layer.weight.shape
        self.grand_hypernetwork = nn.ModuleList([
            QT_HyperNet(
                vocab_size * r + r * hidden_size,
                1,
                n_sub_hypernetwork,
                chunk_size,
                qnn_depth,
                circuit_cls=circuit_cls,
                sharing=sharing,
            )
            for _ in range(n_sub_hypernetwork)
        ]).to(device=original_layer.weight.device)
        self.original_layer.requires_grad_(False)

    def forward(self, x):
        vocab_size, hidden_size = self.original_layer.weight.shape
        a_size = vocab_size * self.r
        n_weights = a_size + self.r * hidden_size
        gen_weights = [sub_hypernetwork() for sub_hypernetwork in self.grand_hypernetwork]
        self.generated_weights = torch.cat(gen_weights, dim=0).view(-1)[:n_weights]
        self.generated_weights_A = self.generated_weights[:a_size].view(vocab_size, self.r).to(self.dtype)
        self.generated_weights_B = self.generated_weights[a_size:].view(self.r, hidden_size).to(self.dtype)
        self._materialized_lora = None

        batch_size, seq_len, hidden_size = x.size()
        x_reshaped = self.dropout(x).reshape(-1, hidden_size)
        delta = (x_reshaped @ self.generated_weights_B.t()) @ self.generated_weights_A.t()
        delta = delta * (self.alpha / self.r)
        delta = delta.view(batch_size, seq_len, self.generated_weights_A.shape[0])
        return self.original_layer(x) + delta


# Block 7. Expose one model class per method and freeze the pretrained backbone.
class _GPT2Adapter(nn.Module):
    def __init__(self, gpt2_model):
        super().__init__()
        self.gpt2_model = gpt2_model
        self.gpt2_model.requires_grad_(False)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        return self.gpt2_model(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels, **kwargs
        )


class LoRAGPT2(_GPT2Adapter):
    """Plain LoRA with trainable A and B at the GPT-2 language-model head."""

    def __init__(self, gpt2_model, rank=4, alpha=None, dropout=0.05):
        super().__init__(gpt2_model)
        if alpha is None:
            alpha = 2 * rank
        self.gpt2_model.lm_head = LoRAHead(
            self.gpt2_model.lm_head, rank=rank, alpha=alpha, dropout=dropout
        )

    @property
    def adapter(self):
        return self.gpt2_model.lm_head.lora


class QPA_LoRAGPT2(_GPT2Adapter):
    """Generate the LoRA factors with the original QPA circuit and mapper."""

    circuit_cls = QLayer

    def __init__(
        self, gpt2_model, n_sub_hypernetwork=1, LoRA_rank=4, chunk_size=2048,
        qnn_depth=8, *, temperature=0.0, _sharing=None
    ):
        super().__init__(gpt2_model)
        self.gpt2_model.lm_head = QPA_LoRALayer(
            self.gpt2_model.lm_head,
            r=LoRA_rank,
            alpha=2 * LoRA_rank,
            n_sub_hypernetwork=n_sub_hypernetwork,
            chunk_size=chunk_size,
            qnn_depth=qnn_depth,
            circuit_cls=partial(self.circuit_cls, temperature=temperature),
            sharing=_sharing,
        )

    @property
    def adapter(self):
        return self.gpt2_model.lm_head.grand_hypernetwork


class EQPA_LoRAGPT2(QPA_LoRAGPT2):
    """Generate E1 LoRA factors with fixed sharing, or the legacy dense mapper."""

    circuit_cls = EQLayer

    def __init__(
        self, gpt2_model, n_sub_hypernetwork=1, LoRA_rank=4, chunk_size=2048,
        qnn_depth=8, *, temperature=0.0, sharing=1.0
    ):
        sharing = _validate_sharing(sharing, temperature)
        super().__init__(
            gpt2_model, n_sub_hypernetwork, LoRA_rank, chunk_size, qnn_depth,
            temperature=temperature, _sharing=sharing,
        )


# Block 8. Reuse the adapter heads with Gemma 2's native output and loss.
class _Gemma2HeadMixin:
    @property
    def weight(self):
        # Gemma 2 generation reads lm_head.weight.dtype for its attention mask.
        return self.original_layer.weight

    def forward(self, inputs):
        # Keep adapter parameters in FP32 when the pretrained Gemma 2 is BF16 or FP16.
        # An existing caller autocast context takes precedence.
        if (
            inputs.dtype in (torch.bfloat16, torch.float16)
            and not torch.is_autocast_enabled(inputs.device.type)
        ):
            with torch.autocast(device_type=inputs.device.type, dtype=inputs.dtype):
                return super().forward(inputs)
        return super().forward(inputs)


class _Gemma2LoRAHead(_Gemma2HeadMixin, LoRAHead):
    pass


class _Gemma2QPALoRAHead(_Gemma2HeadMixin, QPA_LoRALayer):
    pass


class _Gemma2Adapter(nn.Module):
    def __init__(self, gemma2_model):
        super().__init__()
        if gemma2_model.config.model_type != "gemma2":
            raise ValueError("Pass a pretrained Gemma2ForCausalLM model.")
        self.gemma2_model = gemma2_model
        self.gemma2_model.requires_grad_(False)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        return self.gemma2_model(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels, **kwargs
        )


class LoRAGemma2(_Gemma2Adapter):
    """Plain LoRA on Gemma 2's lm_head, with the paper's zero-dropout default."""

    def __init__(self, gemma2_model, rank=4, alpha=None, dropout=0.0):
        super().__init__(gemma2_model)
        if alpha is None:
            alpha = 2 * rank
        self.gemma2_model.lm_head = _Gemma2LoRAHead(
            self.gemma2_model.lm_head, rank=rank, alpha=alpha, dropout=dropout
        )

    @property
    def adapter(self):
        return self.gemma2_model.lm_head.lora


class QPA_LoRAGemma2(_Gemma2Adapter):
    """Generate Gemma 2's lm_head LoRA factors with the original QPA circuit."""

    circuit_cls = QLayer

    def __init__(
        self, gemma2_model, n_sub_hypernetwork=1, LoRA_rank=4, chunk_size=8192,
        qnn_depth=8, *, dropout=0.0, temperature=0.0, _sharing=None
    ):
        super().__init__(gemma2_model)
        self.gemma2_model.lm_head = _Gemma2QPALoRAHead(
            self.gemma2_model.lm_head,
            r=LoRA_rank,
            alpha=2 * LoRA_rank,
            n_sub_hypernetwork=n_sub_hypernetwork,
            chunk_size=chunk_size,
            qnn_depth=qnn_depth,
            circuit_cls=partial(self.circuit_cls, temperature=temperature),
            dropout=dropout,
            sharing=_sharing,
        )

    @property
    def adapter(self):
        return self.gemma2_model.lm_head.grand_hypernetwork


class EQPA_LoRAGemma2(QPA_LoRAGemma2):
    """Generate Gemma 2 E1 factors with fixed sharing, or the legacy dense mapper."""

    circuit_cls = EQLayer

    def __init__(
        self, gemma2_model, n_sub_hypernetwork=1, LoRA_rank=4, chunk_size=8192,
        qnn_depth=8, *, dropout=0.0, temperature=0.0, sharing=1.0
    ):
        sharing = _validate_sharing(sharing, temperature)
        super().__init__(
            gemma2_model, n_sub_hypernetwork, LoRA_rank, chunk_size, qnn_depth,
            dropout=dropout, temperature=temperature, _sharing=sharing,
        )



# Block 9. Apply the matched CPT/IFT presets to the Gemma 2 2B decoder.
class _Gemma2ProjectionPreset(NamedTuple):
    lora_rank: int
    qpa_chunk_size: int
    eqpa_chunk_size: int


# Projection weights have shape (out_features, in_features).
_GEMMA2_2B_PROJECTIONS = (
    ("self_attn", "q_proj", (2048, 2304)),
    ("self_attn", "k_proj", (1024, 2304)),
    ("self_attn", "v_proj", (1024, 2304)),
    ("self_attn", "o_proj", (2304, 2048)),
    ("mlp", "gate_proj", (9216, 2304)),
    ("mlp", "up_proj", (9216, 2304)),
    ("mlp", "down_proj", (2304, 9216)),
)

_GEMMA2_BLOCK_PRESETS = {
    "cpt": {
        "q_proj": _Gemma2ProjectionPreset(23, 1865, 2298),
        "k_proj": _Gemma2ProjectionPreset(32, 2060, 2492),
        "v_proj": _Gemma2ProjectionPreset(32, 2060, 2492),
        "o_proj": _Gemma2ProjectionPreset(23, 1865, 2298),
        "gate_proj": _Gemma2ProjectionPreset(16, 4418, 4848),
        "up_proj": _Gemma2ProjectionPreset(16, 4418, 4848),
        "down_proj": _Gemma2ProjectionPreset(15, 4068, 4499),
    },
    "ift": {
        "q_proj": _Gemma2ProjectionPreset(23, 1865, 2298),
        "k_proj": _Gemma2ProjectionPreset(32, 2060, 2492),
        "v_proj": _Gemma2ProjectionPreset(32, 2060, 2492),
        "o_proj": _Gemma2ProjectionPreset(23, 1865, 2298),
        "gate_proj": _Gemma2ProjectionPreset(12, 3021, 3452),
        "up_proj": _Gemma2ProjectionPreset(12, 3021, 3452),
        "down_proj": _Gemma2ProjectionPreset(12, 3022, 3451),
    },
}


class _Gemma2BlockAdapter(_Gemma2Adapter):
    def __init__(self, gemma2_model, *, preset, dropout=0.0):
        if preset not in _GEMMA2_BLOCK_PRESETS:
            raise ValueError("Gemma 2 block preset must be 'cpt' or 'ift'.")
        if getattr(getattr(gemma2_model, "config", None), "model_type", None) != "gemma2":
            raise ValueError("Pass a fresh Gemma 2 2B causal language model.")
        layers = getattr(getattr(gemma2_model, "model", None), "layers", ())
        if len(layers) != 26:
            raise ValueError("Gemma 2 2B block presets require 26 decoder blocks.")

        config = _GEMMA2_BLOCK_PRESETS[preset]
        projections = []
        for block_index, block in enumerate(layers):
            for group, name, shape in _GEMMA2_2B_PROJECTIONS:
                parent = getattr(block, group, None)
                original = getattr(parent, name, None)
                if not isinstance(original, nn.Linear) or tuple(original.weight.shape) != shape:
                    raise ValueError(
                        "Expected an unwrapped Gemma 2 2B Linear at "
                        "model.layers.{}.{}.{} with weight shape {}.".format(
                            block_index, group, name, shape
                        )
                    )
                projections.append((parent, name, original))

        super().__init__(gemma2_model)
        self.preset = preset
        replacements = [
            (parent, name, self._wrap_projection(original, config[name], dropout).train(original.training))
            for parent, name, original in projections
        ]
        for parent, name, adapted in replacements:
            setattr(parent, name, adapted)

    def _wrap_projection(self, original, config, dropout):
        raise NotImplementedError

    @property
    def adapter(self):
        # Build a view of the registered adapter modules for optimizer/checkpoint
        # callers. Registering it on self would duplicate keys in state_dict().
        return nn.ModuleList([
            nn.ModuleDict({
                name: getattr(getattr(getattr(block, group), name), self._adapter_attr)
                for group, name, _ in _GEMMA2_2B_PROJECTIONS
            })
            for block in self.gemma2_model.model.layers
        ])


class LoRAGemma2Blocks(_Gemma2BlockAdapter):
    """Plain LoRA on all seven block projections using the CPT or IFT ranks."""

    _adapter_attr = "lora"

    def _wrap_projection(self, original, config, dropout):
        rank = config.lora_rank
        return _Gemma2LoRAHead(original, rank=rank, alpha=2 * rank, dropout=dropout)


class QPA_LoRAGemma2Blocks(_Gemma2BlockAdapter):
    """Block QPA using depth 4, rank 4, and one hypernetwork per projection."""

    _adapter_attr = "grand_hypernetwork"
    _circuit_cls = QLayer
    _rank = 4
    _depth = 4
    _sharing = None
    _chunk_field = "qpa_chunk_size"

    def __init__(self, gemma2_model, *, preset, dropout=0.0, batched_circuits=False,
                 circuit_batch_blocks=1, gaussian_init=True):
        if not isinstance(circuit_batch_blocks, int) or not 1 <= circuit_batch_blocks <= 26:
            raise ValueError("circuit_batch_blocks must be an integer from 1 to 26.")
        if circuit_batch_blocks > 1 and not batched_circuits:
            raise ValueError("Cross-block circuit batching requires batched_circuits=True.")
        self.gaussian_init = gaussian_init
        super().__init__(gemma2_model, preset=preset, dropout=dropout)
        self.circuit_batch_blocks = circuit_batch_blocks
        if batched_circuits:
            self._install_batched_circuits(circuit_batch_blocks)

    def _install_batched_circuits(self, circuit_batch_blocks):
        decoder = self.gemma2_model.model
        engines = nn.ModuleDict()
        eqpa = self._circuit_cls is EQLayer
        block_groups = []
        for block in decoder.layers:
            groups = {}
            for group, name, _ in _GEMMA2_2B_PROJECTIONS:
                projection = getattr(getattr(block, group), name)
                net = projection.grand_hypernetwork[0]
                width = str(net.n_qubit)
                groups.setdefault(width, []).append(net)
                if width not in engines:
                    device = next(net.QuantumNN.parameters()).device
                    engines[width] = _BatchedCircuit(int(width), self._depth, eqpa).to(device)
            block_groups.append((block, groups))

        def bind(groups):
            batches = {}
            for width, nets in groups.items():
                circuits = tuple(net.QuantumNN for net in nets)
                rotations = _circuit_gates(circuits, "rx_layers" if eqpa else "ry_layers")
                phase_gates = _circuit_gates(circuits, "rzz_layers") if eqpa else ()
                batches[width] = (nets, circuits, rotations, phase_gates)
            return batches

        scope = {"active": False}
        if circuit_batch_blocks > 1:
            for start in range(0, len(block_groups), circuit_batch_blocks):
                window = block_groups[start:start + circuit_batch_blocks]
                window_groups = {}
                for _, groups in window:
                    for width, nets in groups.items():
                        window_groups.setdefault(width, []).extend(nets)
                window_batches = bind(window_groups)
                for index, (block, groups) in enumerate(window):
                    block.register_forward_pre_hook(partial(
                        self._prepare_circuit_window, engines, scope, bind(groups),
                        window_batches if index == 0 else None,
                    ))
            decoder.register_forward_pre_hook(partial(self._enter_circuit_scope, scope))
            decoder.register_forward_hook(
                partial(self._leave_circuit_scope, scope, block_groups), always_call=True
            )
        else:
            for block, groups in block_groups:
                block.register_forward_pre_hook(partial(self._prepare_circuits, engines, bind(groups)))

        for block, groups in block_groups:
            block.register_forward_hook(
                partial(self._clear_circuits, groups), always_call=True
            )
        self.batched_circuit_engines = engines

    @staticmethod
    def _enter_circuit_scope(scope, decoder, inputs):
        scope["active"] = decoder.training and torch.is_grad_enabled()

    @classmethod
    def _leave_circuit_scope(cls, scope, block_groups, decoder, inputs, output):
        if scope["active"]:
            scope["active"] = False
            # Any unused rows from later blocks must be discarded after an OOM
            # or an interrupted decoder forward.
            for block, groups in block_groups:
                cls._clear_circuits(groups, block, inputs, output)

    @classmethod
    def _prepare_circuit_window(cls, engines, scope, local_batches, window_batches, block, inputs):
        # A standalone block call has no decoder scope and uses its own batch.
        batches = window_batches if scope["active"] else local_batches
        if batches is not None:
            cls._prepare_circuits(engines, batches, block, inputs)

    @staticmethod
    def _prepare_circuits(engines, batches, block, inputs):
        # Inference and materialized adapter evaluation skip the training path.
        if not block.training or not torch.is_grad_enabled():
            return
        for width, (nets, circuits, rotations, phase_gates) in batches.items():
            if any(circuit.temperature != 0.0 for circuit in circuits):
                continue
            probabilities = engines[width](rotations, phase_gates, len(nets))
            for net, row in zip(nets, probabilities.unbind()):
                net._batched_probabilities = row

    @staticmethod
    def _clear_circuits(groups, block, inputs, output):
        # Also clear any score left unused by an interrupted/OOM forward.
        for nets in groups.values():
            for net in nets:
                net.__dict__.pop("_batched_probabilities", None)

    def _wrap_projection(self, original, config, dropout):
        adapted = _Gemma2QPALoRAHead(
            original,
            r=self._rank,
            alpha=2 * self._rank,
            n_sub_hypernetwork=1,
            chunk_size=getattr(config, self._chunk_field),
            qnn_depth=self._depth,
            circuit_cls=self._circuit_cls,
            dropout=dropout,
            sharing=self._sharing,
        )
        if self.gaussian_init:
            out_features, in_features = original.weight.shape
            a, b = _initial_lora_factors(out_features, in_features, self._rank)
            adapted.grand_hypernetwork[0].initialize_lora_factors(a, b)
        return adapted


class EQPA_LoRAGemma2Blocks(QPA_LoRAGemma2Blocks):
    """Block E1 EQPA using depth 8, rank 16, sharing 0.75, and one hypernetwork."""

    _circuit_cls = EQLayer
    _rank = 16
    _depth = 8
    _sharing = 0.75
    _chunk_field = "eqpa_chunk_size"
