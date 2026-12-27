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
    qpa = QPA_LoRAGPT2(base, 1, 4, 2048, 8)
    eqpa = EQPA_LoRAGPT2(base, 1, 4, 2048, 8)

    gemma_plain = LoRAGemma2(gemma_base)
    gemma_qpa = QPA_LoRAGemma2(gemma_base, 1, 4, 8192, 8)
    gemma_eqpa = EQPA_LoRAGemma2(gemma_base, 1, 4, 8192, 8)
"""

import math
import random

import torch
import torch.nn as nn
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


def _process_probabilities(qdev, n_wires):
    state_mag = qdev.get_states_1d().abs()[0]
    x = state_mag.abs().square().reshape(2 ** n_wires, 1)
    easy_scale_coeff = 2 ** (n_wires - 1)
    gamma, beta, alpha = 0.1, 0.60, 0.15
    x = (beta * torch.tanh(gamma * easy_scale_coeff * x)) ** alpha
    return x - x.mean()


# Block 3. Preserve the authors' QPA circuit: |0>, then RY and a CNOT ladder.
class QLayer(nn.Module):
    def __init__(self, n_blocks, n_qubits_):
        super().__init__()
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
        return _process_probabilities(qdev, self.n_wires)


# Block 4. Preserve the supplied E1 circuit: |+>, then open-chain RZZ and RX.
class EQLayer(nn.Module):
    ansatz = "E1"
    init_state = "plus"  # Set to "zero" for the supplied E1-prime option.

    def __init__(self, n_blocks, n_qubits_):
        super().__init__()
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
        return _process_probabilities(qdev, self.n_wires)


# Block 5. Share the original QPA mapping network between QPA and EQPA.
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


def _run_mapping_layer(layer, inputs):
    if torch.is_grad_enabled():
        return checkpoint(layer, inputs, use_reentrant=True)
    return layer(inputs)


class QT_HyperNet(nn.Module):
    def __init__(
        self, vocab_size, hidden_size, n_sub_hypernetwork, chunk_size, qnn_depth,
        *, circuit_cls=QLayer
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

        self.MappingNetwork = MappingModel(
            self.n_qubit + 1, [32, 64, 128, 128, 64, 32], self.out_dim_MPS
        )
        self.fc1 = nn.Linear(self.out_dim_MPS, self.out_dim_MLP)

    def forward(self):
        probs = self.QuantumNN().flatten()[:self.batch_size]
        probs = probs.reshape(self.batch_size, 1, 1)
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
        values = values - values.mean()
        if probs.is_cuda:
            torch.cuda.empty_cache()
        return values


# Block 6. Put the generated factors into the original LoRA head calculation.
class QPA_LoRALayer(nn.Module):
    def __init__(
        self, original_layer, r, alpha, n_sub_hypernetwork, chunk_size, qnn_depth,
        *, circuit_cls=QLayer, dropout=0.05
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
        self, gpt2_model, n_sub_hypernetwork=1, LoRA_rank=4, chunk_size=2048, qnn_depth=8
    ):
        super().__init__(gpt2_model)
        self.gpt2_model.lm_head = QPA_LoRALayer(
            self.gpt2_model.lm_head,
            r=LoRA_rank,
            alpha=2 * LoRA_rank,
            n_sub_hypernetwork=n_sub_hypernetwork,
            chunk_size=chunk_size,
            qnn_depth=qnn_depth,
            circuit_cls=self.circuit_cls,
        )

    @property
    def adapter(self):
        return self.gpt2_model.lm_head.grand_hypernetwork


class EQPA_LoRAGPT2(QPA_LoRAGPT2):
    """Generate the LoRA factors with the supplied E1 circuit and QPA mapper."""

    circuit_cls = EQLayer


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
        qnn_depth=8, *, dropout=0.0
    ):
        super().__init__(gemma2_model)
        self.gemma2_model.lm_head = _Gemma2QPALoRAHead(
            self.gemma2_model.lm_head,
            r=LoRA_rank,
            alpha=2 * LoRA_rank,
            n_sub_hypernetwork=n_sub_hypernetwork,
            chunk_size=chunk_size,
            qnn_depth=qnn_depth,
            circuit_cls=self.circuit_cls,
            dropout=dropout,
        )

    @property
    def adapter(self):
        return self.gemma2_model.lm_head.grand_hypernetwork


class EQPA_LoRAGemma2(QPA_LoRAGemma2):
    """Generate Gemma 2's lm_head LoRA factors with the supplied E1 circuit."""

    circuit_cls = EQLayer
