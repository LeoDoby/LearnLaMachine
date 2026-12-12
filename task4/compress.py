"""
Compression primitives used by the experiment scripts.

1. Quantization (post-training, no retraining)
   - to_bf16:          store every weight in bfloat16 (16 bits instead of 32) and compute in bf16.
   - quantize_int8:    dynamic int8 quantization of the nn.Linear layers (weights stored in int8,
                       activations quantized on the fly at each forward, integer matmuls).
                       Jacob et al. 2018, "Quantization and Training of Neural Networks for
                       Efficient Integer-Arithmetic-Only Inference".
   - fake_quantize:    simulate k-bit weights (k = 2..8), per output channel or per group of
                       weights, round-to-nearest. Used to study accuracy vs number of bits.
                       Accuracy is exact, the size is computed (no k-bit kernels on CPU).
2. Pruning
   - magnitude_prune:  unstructured pruning, set the smallest |w| of all Linear layers to 0
                       (global threshold). Han et al. 2015 "Learning both Weights and
                       Connections for Efficient Neural Networks" / 2016 "Deep Compression".
   - drop_vit_layers:  structured pruning: remove whole transformer blocks.
                       Sajjad et al. 2020 "On the Effect of Dropping Layers of Pre-trained
                       Transformer Models"; Fan et al. 2019 "Reducing Transformer Depth on
                       Demand with Structured Dropout" (LayerDrop).
3. Knowledge distillation (see distill.py) - Hinton et al. 2015.
"""

from __future__ import annotations

import copy

import torch
from torch import nn


def linear_layers(model: nn.Module) -> list[tuple[str, nn.Linear]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]


# --------------------------------------------------------------------------- quantization


class CastInput(nn.Module):
    """Run a model whose weights are in `dtype`: cast the input in, cast logits back to fp32."""

    def __init__(self, model: nn.Module, dtype: torch.dtype):
        super().__init__()
        self.model = model
        self.dtype = dtype

    def forward(self, x):
        return self.model(x.to(self.dtype)).float()


def to_bf16(model: nn.Module) -> nn.Module:
    return CastInput(copy.deepcopy(model).to(torch.bfloat16), torch.bfloat16)


def quantize_int8(model: nn.Module, per_channel: bool = True) -> nn.Module:
    """Dynamic int8 quantization of all nn.Linear layers (one scale per output channel or per tensor)."""
    from torch.ao.quantization import default_dynamic_qconfig, per_channel_dynamic_qconfig, quantize_dynamic

    qconfig = per_channel_dynamic_qconfig if per_channel else default_dynamic_qconfig
    return quantize_dynamic(copy.deepcopy(model), {nn.Linear: qconfig}, dtype=torch.qint8)


@torch.no_grad()
def fake_quantize(model: nn.Module, bits: int, group_size: int | None = None) -> tuple[nn.Module, float]:
    """
    Symmetric round-to-nearest quantization of the nn.Linear weights to `bits` bits:
        w_q = s * clamp(round(w / s), -2^(b-1)+1, 2^(b-1)-1),   s = max|w| / (2^(b-1)-1)
    with one scale s per output channel (group_size=None) or per group of `group_size`
    consecutive input weights (finer scales -> smaller error, a bit more storage).

    Returns (model with de-quantized fp32 weights, theoretical size in MB):
    k bits per Linear weight + one fp16 scale per channel/group + everything else in fp32.
    """
    model = copy.deepcopy(model)
    qmax = 2 ** (bits - 1) - 1
    linear_bits = 0
    for _, lin in linear_layers(model):
        w = lin.weight
        out_f, in_f = w.shape
        g = in_f if group_size is None else group_size
        wg = w.reshape(out_f, in_f // g, g)
        s = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
        wq = (wg / s).round().clamp(-qmax, qmax) * s
        w.copy_(wq.reshape(out_f, in_f))
        linear_bits += w.numel() * bits + s.numel() * 16
    lin_param_ids = {id(lin.weight) for _, lin in linear_layers(model)}
    other_bits = sum(p.numel() * 32 for p in model.parameters() if id(p) not in lin_param_ids)
    other_bits += sum(b.numel() * b.element_size() * 8 for b in model.buffers())
    return model, (linear_bits + other_bits) / 8 / 1e6


# --------------------------------------------------------------------------- pruning


@torch.no_grad()
def magnitude_prune(model: nn.Module, sparsity: float, random: bool = False, seed: int = 0) -> nn.Module:
    """
    Global unstructured pruning of the nn.Linear weights: the fraction `sparsity` of weights
    with the smallest |w| (over ALL layers together) are set to zero.
    random=True removes random weights instead (baseline: is the magnitude criterion useful?).
    """
    model = copy.deepcopy(model)
    weights = [lin.weight for _, lin in linear_layers(model)]
    if sparsity <= 0:
        return model
    if random:
        gen = torch.Generator().manual_seed(seed)
        for w in weights:
            w.mul_((torch.rand(w.shape, generator=gen) >= sparsity).to(w.dtype))
        return model
    # exact global threshold (k-th smallest |w|) computed on all weights at once
    all_abs = torch.cat([w.abs().flatten() for w in weights])
    k = int(sparsity * all_abs.numel())
    threshold = all_abs.kthvalue(k).values
    for w in weights:
        w.mul_((w.abs() > threshold).to(w.dtype))
    return model


def sparsity_per_layer(model: nn.Module) -> dict[str, float]:
    return {n: float((lin.weight == 0).float().mean()) for n, lin in linear_layers(model)}


def drop_vit_layers(wrapper: nn.Module, keep: list[int]) -> nn.Module:
    """
    ViT (HF ViTForImageClassification inside an HFWrapper): keep only the encoder blocks
    whose indices are in `keep` (in that order). The other blocks are deleted -> fewer
    parameters AND proportionally less computation.
    """
    wrapper = copy.deepcopy(wrapper)
    vit = wrapper.model.vit
    vit.layers = nn.ModuleList([vit.layers[i] for i in keep])  # transformers >= 5 (was vit.encoder.layer)
    wrapper.model.config.num_hidden_layers = len(keep)
    return wrapper


def layers_to_keep(n_layers: int, n_drop: int, strategy: str) -> list[int]:
    """
    Which blocks to keep when dropping n_drop of n_layers (Sajjad et al. 2020 strategies):
      top:       drop the last blocks (closest to the classifier)
      bottom:    drop the first blocks (closest to the input)
      alternate: drop every other block, starting from the top
      middle:    drop blocks in the middle, keep both ends
    """
    idx = list(range(n_layers))
    if strategy == "top":
        return idx[: n_layers - n_drop]
    if strategy == "bottom":
        return idx[n_drop:]
    if strategy == "alternate":
        dropped = set(list(range(n_layers - 2, -1, -2))[:n_drop])  # 10, 8, 6, ...
        if len(dropped) < n_drop:  # more than half: then drop odd ones too
            dropped |= set([i for i in range(n_layers - 1, -1, -2)][: n_drop - len(dropped)])
        return [i for i in idx if i not in dropped]
    if strategy == "middle":
        start = (n_layers - n_drop) // 2
        return idx[:start] + idx[start + n_drop :]
    raise ValueError(strategy)
