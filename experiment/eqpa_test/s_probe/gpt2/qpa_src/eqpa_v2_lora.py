import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from transformers import GPT2Tokenizer, GPT2LMHeadModel, GPT2Model, AdamW, get_linear_schedule_with_warmup
from datasets import load_dataset
from torch.utils.data import DataLoader
import numpy as np 
from torch.utils.checkpoint import checkpoint
import random 
import time
import math 
import torchquantum as tq
import torchquantum.functional as tqf  # EQPA: for the initial Hadamard layer



# Evaluation function to calculate loss and perplexity
def evaluate_model(model, data_loader):
    model.eval()
    total_loss = 0
    num_batches = 0
    with torch.no_grad():
        for i, batch in enumerate(data_loader):
            since_batch = time.time()
            inputs = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = inputs.clone().to(device)
            outputs = model(inputs, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            total_loss += loss.item()
            num_batches += 1
            print(f"Step [{i+1}/{len(data_loader)}], batch time: {time.time() - since_batch:.2f}, Loss: {loss.item()}")

    avg_loss = total_loss / num_batches
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity


def generate_qubit_states_torch(n_qubit, num_vectors):
    # Calculate the total number of possible combinations
    total_combinations = 2 ** n_qubit
    if num_vectors > total_combinations:
        raise ValueError(f"Number of vectors requested ({num_vectors}) exceeds the total number of unique combinations ({total_combinations}).")
    
    # Generate random unique indices
    random_indices = random.sample(range(total_combinations), num_vectors)
    random_indices = torch.tensor(random_indices, dtype=torch.int64).unsqueeze(1)
    
    # Convert indices to binary representation and then to -1 and 1
    qubit_states = ((random_indices.unsqueeze(2) & (1 << torch.arange(n_qubit, dtype=torch.int64))) > 0).float() * 2 - 1
    
    return qubit_states

class MappingModel(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size):
        super().__init__()
        # Initialize layers: an input layer, multiple hidden layers, and an output layer
        self.input_layer = nn.Linear(input_size, hidden_sizes[0])
        self.hidden_layers = nn.ModuleList([nn.Linear(hidden_sizes[i], hidden_sizes[i+1]) for i in range(len(hidden_sizes)-1)])
        self.output_layer = nn.Linear(hidden_sizes[-1], output_size)
        
    def forward(self, X):
        X = X.type_as(self.input_layer.weight)
        X = self.input_layer(X)
        for hidden in self.hidden_layers:
            X = hidden(X)
        output = self.output_layer(X)
        return output

class QLayer(nn.Module):
    # ------------------------------------------------------------------
    # EQPA: this class is the ONLY change from the authors' qpa_lora.py.
    # Authors' ansatz: |0>^n, then L x [RY on every qubit -> CNOT ladder].
    # EQPA "E1" ansatz: |+>^n, then L x [RZZ on the n-1 open-chain bonds
    # (0,1)..(n-2,n-1), independent angles -> RX on every qubit, independent
    # angles]. Every gate commutes with P = X^{(x)n} (Z2 equivariant); the
    # dynamical Lie algebra is so(2n). Parameters per block: (n-1) + n.
    # Readout and post-processing below are unchanged from the authors.
    # ------------------------------------------------------------------
    ansatz = "E1"
    init_state = "plus"   # "plus": |+>^n (P-even input, the EQNN default); "zero": |0>^n

    def __init__(self, n_blocks, n_qubits_):
        super().__init__()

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
        qdev = tq.QuantumDevice(
            n_wires=self.n_wires, bsz=1, device=next(self.parameters()).device
        )
        device=next(self.parameters()).device
        easy_scale_coeff = 2**(self.n_wires-1)
        gamma = 0.1
        beta  = 0.60
        alpha = 0.15
        if self.init_state == "plus":
            for w in range(self.n_wires):
                tqf.hadamard(qdev, wires=w)
        for k in range(self.n_blocks):
            self.rzz_layers[k](qdev)
            self.rx_layers[k](qdev)
            
        state_mag = qdev.get_states_1d().abs()[0] 
        x = torch.abs(state_mag) ** 2
        x = x.reshape(2**(self.n_wires),1)
        x = (beta*torch.tanh(gamma*easy_scale_coeff*x))**(alpha) 
        x = x - torch.mean(x)
        x.to(device)
        return x    

class MultiLayerAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, num_layers):
        super(MultiLayerAttention, self).__init__()
        self.layers = nn.ModuleList([nn.MultiheadAttention(embed_dim, num_heads) for _ in range(num_layers)])
        
    def forward(self, x):
        attn_output = x
        for layer in self.layers:
            attn_output, _ = layer(attn_output, attn_output, attn_output)
        return attn_output
    
# ----------------------------------------------------------------------------------------
# EQPA v2: MLP sharing (ported from the classmate's 20261125 lora_models.py; temperature NOT ported).
# Everything above this block (E1 circuit QLayer, |+>^n input, probability post-processing) and
# everything below it (QPA_LoRALayer, QPA_LoRAGPT2, ...) is identical to eqpa_lora.py.
#
# |+>^n and every E1 gate commute with P = X^{(x)n}, so p_i = p_{ibar}, ibar = 2^n - 1 - i.
# The dense QPA mapper sees [random +-1 bits, q_i] (bits resampled every forward), so chunk i and
# chunk ibar share the same deterministic part (mirror tie). v2 replaces it with:
#   even branch input  u_i = [q_i, b1*b2, ..., b_(n-1)*b_n]   (unchanged under complement)
#   odd  branch input  v_i = [q_i*b1, ..., q_i*b_n]           (flips sign under complement)
# b_j = fixed signed index bits (LSB first, 0 -> -1). Each mapping layer of width d is split into
# d_e = round(s*d) even and d_o = d - d_e odd channels (0<s<1 keeps >= 1 of each), with only
# even->even (with bias) and odd->odd (no bias) connections. fc1 columns are split the same way.
# Only one representative per complementary pair goes through the MLP:
#   s = 0: z_i = O, z_ibar = -O     s = 1: z_i = z_ibar = E (still tied)     else: z_i = E + O, z_ibar = E - O
# s = 0 skips the final mean-centering (it would add an even offset) and freezes the unused fc1 bias.
# s is read from the environment variable EQPA_SHARING (default 0.5), set per run by run.py.
# ----------------------------------------------------------------------------------------
import os

SHARING_DEFAULT = 0.5


def _read_sharing():
    value = float(os.environ.get('EQPA_SHARING', SHARING_DEFAULT))
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError('EQPA_SHARING must be in [0, 1], got {}'.format(value))
    return value


def _sharing_split(width, sharing):
    even = int(math.floor(width * sharing + 0.5))
    if 0.0 < sharing < 1.0:
        even = min(width - 1, max(1, even))
    return even, width - even


class _SharingLinear(nn.Module):
    """Only even->even (bias) and odd->odd (no bias) connections."""

    def __init__(self, input_split, output_split):
        super(_SharingLinear, self).__init__()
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
    """Same widths as MappingModel (n+1 -> 32-64-128-128-64-32 -> 32), split into even/odd groups.
    Like the authors' mapper it has no activation functions."""

    def __init__(self, n_qubits, hidden_sizes, output_size, sharing):
        super(SharingMappingModel, self).__init__()
        self.sharing = sharing
        widths = list(hidden_sizes) + [output_size]
        self.splits = [_sharing_split(width, sharing) for width in widths]
        self.input_layer = _SharingLinear((n_qubits, n_qubits), self.splits[0])
        self.hidden_layers = nn.ModuleList([
            _SharingLinear(self.splits[i], self.splits[i + 1]) for i in range(len(hidden_sizes) - 1)])
        self.output_layer = _SharingLinear(self.splits[-2], self.splits[-1])
        self.output_even = self.splits[-1][0]

    def forward(self, inputs):
        # inputs: [..., n bits, q]
        inputs = inputs.type_as(next(self.parameters()))
        q = inputs[..., -1:]
        bits = inputs[..., :-1]
        even_inputs = torch.cat((q, bits[..., :-1] * bits[..., 1:]), dim=-1)
        odd_inputs = q * bits
        values = self.input_layer(torch.cat((even_inputs, odd_inputs), dim=-1))
        for layer in self.hidden_layers:
            values = layer(values)
        return self.output_layer(values)


class QT_HyperNet(nn.Module):
    def __init__(self, vocab_size, hidden_size, n_sub_hypernetwork, chunk_size, qnn_depth):
        super(QT_HyperNet, self).__init__()

        self.n_sub_hypernetwork = n_sub_hypernetwork
        self.weight_length = int(np.ceil((vocab_size * hidden_size) / self.n_sub_hypernetwork ))

        self.out_dim_MPS = 32
        self.out_dim_MLP = chunk_size
        self.batch_size = int(np.ceil((self.weight_length/self.out_dim_MLP)))
        self.dropout = nn.Dropout(p=0.)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.n_qubit_qt = int(np.ceil(np.log2(self.batch_size)))
        self.n_qubit = self.n_qubit_qt
        self.q_depth    = qnn_depth
        self.QuantumNN = QLayer(self.q_depth, self.n_qubit_qt).to(self.device)
        if self.QuantumNN.init_state != "plus":
            raise ValueError("EQPA v2 sharing needs the |+>^n E1 circuit (p_i = p_ibar).")
        if self.n_qubit < 2:
            raise ValueError("EQPA v2 sharing needs at least 2 qubits.")

        self.mapper = "sharing"
        self.sharing = _read_sharing()
        self.MappingNetwork = SharingMappingModel(self.n_qubit, [32, 64, 128, 128, 64, 32],
                                                  self.out_dim_MPS, self.sharing)
        self.fc1 = nn.Linear(self.out_dim_MPS, self.out_dim_MLP)
        if self.sharing == 0.0:
            self.fc1.bias.requires_grad_(False)   # pure odd readout has no even bias

    def forward(self):
        probs = self.QuantumNN().flatten()
        # s_probe edit: EQPA_QSCALE=1 rescales p_i by 2^n so q_i is O(1) instead of ~2^-n
        if os.environ.get('EQPA_QSCALE', '0') == '1':
            probs = probs * (2 ** self.n_qubit)
        count = 2 ** (self.n_qubit - 1)                       # representatives i = 0 .. 2^(n-1)-1
        indices = torch.arange(count, dtype=torch.int64, device=probs.device)
        masks = 1 << torch.arange(self.n_qubit, dtype=torch.int64, device=probs.device)
        bits = ((indices[:, None] & masks) > 0).to(probs.dtype) * 2 - 1   # partner ibar has -bits
        batch_data = torch.cat((bits, probs[:count, None]), dim=-1).unsqueeze(1)
        batch_data.requires_grad_()

        hidden = checkpoint(self.MappingNetwork, batch_data)
        hidden = checkpoint(self.dropout, hidden)
        even_width = self.MappingNetwork.output_even
        even = None if self.sharing == 0.0 else checkpoint(
            lambda x: F.linear(x, self.fc1.weight[:, :even_width], self.fc1.bias), hidden[..., :even_width])
        odd = None if self.sharing == 1.0 else checkpoint(
            lambda x: F.linear(x, self.fc1.weight[:, even_width:], None), hidden[..., even_width:])
        if self.sharing == 0.0:
            z_i, z_bar = odd, -odd
        elif self.sharing == 1.0:
            z_i, z_bar = even, even
        else:
            z_i, z_bar = even + odd, even - odd
        # rows 0..count-1 are i; reversed z_bar rows are count..2^n-1; keep the first batch_size chunks
        values = torch.cat((z_i, z_bar.flip(0)), dim=0)[:self.batch_size]
        torch.cuda.empty_cache()

        values = values.reshape(-1)[:self.weight_length]
        if self.sharing != 0.0:
            values = values - values.mean()
        torch.cuda.empty_cache()
        return values



class QPA_LoRALayer(nn.Module):
    def __init__(self, original_layer, r, alpha, n_sub_hypernetwork, chunk_size, qnn_depth):
        super(QPA_LoRALayer, self).__init__()
        self.original_layer = original_layer
        self.r = r
        self.alpha = alpha
        self.dropout = nn.Dropout(p=0.05)
        self.dtype = torch.float32  # Ensure all tensors are of this type

        # Generate the parameters of A and B
        self.grand_hypernetwork = nn.ModuleList([
            QT_HyperNet(
                original_layer.weight.size(0)*r + r*original_layer.weight.size(1),  
                1, 
                n_sub_hypernetwork, chunk_size, qnn_depth)
            for _ in range(n_sub_hypernetwork)]).cuda()
        
        # Freeze the original layer's parameters
        for param in self.original_layer.parameters():
            param.requires_grad = False
            
    def forward(self, x):

        gen_weights = []
        for sub_hypernetwork in self.grand_hypernetwork:
            gen_weights.append(sub_hypernetwork())
        self.generated_weights = torch.cat(gen_weights, dim=0).view(-1)[:self.original_layer.weight.size(0)*self.r + self.r*self.original_layer.weight.size(1)].cuda()
        self.generated_weights_A = self.generated_weights[:self.original_layer.weight.size(0)*self.r].view(self.original_layer.weight.size(0), self.r).type(self.dtype)
        self.generated_weights_B = self.generated_weights[self.original_layer.weight.size(0)*self.r:].view(self.r, self.original_layer.weight.size(1)).type(self.dtype)

        batch_size, seq_len, hidden_size = x.size()
        x_reshaped = self.dropout(x).view(-1, hidden_size)
        delta = (x_reshaped @ self.generated_weights_B.t()) @ self.generated_weights_A.t()
        delta = delta * (self.alpha / self.r)
        delta = delta.view(batch_size, seq_len, self.generated_weights_A.shape[0])
        return self.original_layer(x) + delta      
    
    
class QPA_LoRAGPT2(nn.Module):
        
    def __init__(self, gpt2_model, n_sub_hypernetwork, LoRA_rank, chunk_size, qnn_depth):
        super(QPA_LoRAGPT2, self).__init__()

        self.gpt2_model = gpt2_model
        
        for name, module in self.gpt2_model.named_modules():
            if name == 'lm_head':
                lora_layer = QPA_LoRALayer(
                    module,
                    r=LoRA_rank,
                    alpha=LoRA_rank*2,
                    n_sub_hypernetwork=n_sub_hypernetwork,
                    chunk_size=chunk_size,
                    qnn_depth=qnn_depth)  
                setattr(self.gpt2_model, name, lora_layer)
            
    def forward(self, input_ids, attention_mask, labels):

        outputs = self.gpt2_model(input_ids, attention_mask=attention_mask, labels = labels)

        
        return outputs
    
class LoRALayer(nn.Module):
    def __init__(self, original_layer, r, alpha):
        super(LoRALayer, self).__init__()
        self.original_layer = original_layer
        self.r = r
        self.alpha = alpha
        self.dropout = nn.Dropout(p=0.0)
        self.A = nn.Parameter(torch.randn(original_layer.weight.size(0), r) * 0.01)
        self.B = nn.Parameter(torch.randn(r, original_layer.weight.size(1)) * 0.01)


        # Freeze the original layer's parameters
        for param in self.original_layer.parameters():
            param.requires_grad = False
            
    def forward(self, x):

        batch_size, seq_len, hidden_size = x.size()
        x_reshaped = self.dropout(x).view(-1, hidden_size)
        delta = (x_reshaped @ self.B.t()) @ self.A.t()
        delta = delta * (self.alpha / self.r)
        delta = delta.view(batch_size, seq_len, self.A.shape[0])
        return self.original_layer(x) + delta    
    
    
class LoRAGPT2(nn.Module):
        
    def __init__(self, gpt2_model):
        super(LoRAGPT2, self).__init__()

        self.gpt2_model = gpt2_model
        
        # Freeze all parameters in the gpt2_model
        for param in self.gpt2_model.parameters():
            param.requires_grad = True 
            
        # Apply LoRA to specific layers
        
        for name, module in self.gpt2_model.named_modules():
            if name == 'lm_head':
                lora_layer = LoRALayer(module, r=LoRA_rank, alpha = LoRA_rank*2) 
                setattr(self.gpt2_model, name, lora_layer)
            
    def forward(self, input_ids, attention_mask, labels):

        outputs = self.gpt2_model(input_ids, attention_mask=attention_mask, labels = labels)
        
        return outputs
        
def tokenize_function(examples):
    return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=128)