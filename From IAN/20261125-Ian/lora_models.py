"""GPT-2 and Gemma 2 lm_head adapters for LoRA, QPA, and E1 EQPA.

Sources: the plain-LoRA head in train_GPT2.py, the QPA implementation in
qpa_lora.py, and the E1 circuit in eqpa_lora.py / qpa_derivation_slides.pdf.

Each wrapper takes an already-loaded GPT2LMHeadModel or Gemma2ForCausalLM and
replaces its lm_head in place. Load a fresh base model for each experiment.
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

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

__all__ = [
    "LoRAGPT2", "QPA_LoRAGPT2", "EQPA_LoRAGPT2",
    "LoRAGemma2", "QPA_LoRAGemma2", "EQPA_LoRAGemma2",
]


# Block 1. Keep the plain LoRA head from train_GPT2.py.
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
        self.lora = nn.ParameterDict({
            "A": nn.Parameter(torch.randn(vocab_size, rank) * 0.01),
            "B": nn.Parameter(torch.randn(rank, hidden_size) * 0.01),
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

    def __init__(self, original_layer, factors, alpha):
        super().__init__()
        self.original_layer = original_layer
        self.alpha = alpha
        self.rank = factors["B"].shape[0]
        self.register_buffer("A", factors["A"].detach().to(original_layer.weight.device).clone())
        self.register_buffer("B", factors["B"].detach().to(original_layer.weight.device).clone())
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


@contextmanager
def classical_lora_evaluation(base):
    """Temporarily install fixed factors, then restore the original training head."""
    head = base.lm_head
    if isinstance(head, MaterializedLoRAHead) or not hasattr(head, "original_layer"):
        yield
        return
    factors = materialize_lora(head)
    base.lm_head = MaterializedLoRAHead(head.original_layer, factors, head.alpha).eval()
    try:
        yield
    finally:
        base.lm_head = head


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
    easy_scale_coeff = 2 ** (n_wires - 1)
    gamma, beta, alpha = 0.1, 0.60, 0.15
    x = (beta * torch.tanh(gamma * easy_scale_coeff * x)) ** alpha
    return x - x.mean()


# Block 3. Preserve the authors' QPA circuit: |0>, then RY and a CNOT ladder.
class _TemperatureCircuit(nn.Module):
    """Store a non-trainable temperature and keep older checkpoints loadable."""

    def __init__(self, *, temperature=0.0):
        super().__init__()
        self.register_buffer("_temperature", torch.tensor(0.0, dtype=torch.float64))
        self.temperature = temperature

    @property
    def temperature(self):
        return self._temperature.item()

    @temperature.setter
    def temperature(self, value):
        value = float(value)
        if math.isnan(value) or value < 0.0:
            raise ValueError("Temperature must be nonnegative, including +inf.")
        self._temperature.fill_(value)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # Older adapter checkpoints have no temperature buffer.
        state_dict.setdefault(prefix + "_temperature", self._temperature.detach().clone())
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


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

    def forward(self):
        if self.sharing is not None and getattr(self.QuantumNN, "temperature", 0.0) != 0.0:
            raise ValueError("EQPA sharing and nonzero temperature cannot be combined.")
        probs = self.QuantumNN().flatten()
        if self.sharing is not None:
            values = self._shared_values(probs)
        else:
            probs = probs[:self.batch_size].reshape(self.batch_size, 1, 1)
            qubit_states = generate_qubit_states_torch(self.n_qubit, self.batch_size)
            batch_data = torch.cat((qubit_states.to(probs.device), probs), dim=2)

            if torch.is_grad_enabled():
                batch_data.requires_grad_()
            values = _run_mapping_layer(self.MappingNetwork, batch_data)
            values = _run_mapping_layer(self.dropout, values)
            values = _run_mapping_layer(self.fc1, values)

        # Preserve the cache calls used in the original CUDA training runs.
        if probs.is_cuda:
            torch.cuda.empty_cache()
        values = values.reshape(-1)[:self.weight_length]
        if self.sharing != 0.0:
            values = values - values.mean()
        if probs.is_cuda:
            torch.cuda.empty_cache()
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
        x_reshaped = self.dropout(x).view(-1, hidden_size)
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

