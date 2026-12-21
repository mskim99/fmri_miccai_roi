"""D. Match TRELLIS sparse-structure velocities using decoder tokens and Q/V LoRA."""

from __future__ import annotations

import math
from collections.abc import Mapping
from functools import partial
from os.path import expanduser

import torch
from torch import nn
from torch.nn import functional as F


def _scale(rank, alpha):
    if (
        type(rank) is not int
        or rank < 1
        or type(alpha) not in (int, float)
        or not math.isfinite(alpha)
        or alpha <= 0
    ):
        raise ValueError("LoRA requires a positive integer rank and finite positive alpha")
    return alpha / rank


def _projections(flow):
    """Validate all original TRELLIS projections before replacing any layer."""
    if getattr(flow, "_roi_lora_merged", False):
        raise ValueError("LoRA already merged. Use a fresh TRELLIS sparse structure flow.")
    layers = {}
    for i, block in enumerate(getattr(flow, "blocks", ())):
        attn = getattr(block, "cross_attn", None)
        q, kv = getattr(attn, "to_q", None), getattr(attn, "to_kv", None)
        if (
            not isinstance(q, nn.Linear)
            or not isinstance(kv, nn.Linear)
            or kv.out_features != 2 * q.out_features
        ):
            raise ValueError(f"Expected unmodified TRELLIS query and fused [K,V] in block {i}")
        for name, layer in (("to_q", q), ("to_kv", kv)):
            layers[f"blocks.{i}.cross_attn.{name}"] = (attn, name, layer, q.out_features)
    if not layers:
        raise ValueError("Expected a TRELLIS flow with cross-attention blocks")
    return layers


class _LoRALinear(nn.Module):
    def __init__(self, base, rows, rank, scale):
        super().__init__()
        self.base = base
        self.scale = scale
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(rows, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        if self.base.out_features == self.lora_B.shape[0]:
            return out + delta.to(out.dtype)
        key, value = out.chunk(2, dim=-1)
        return torch.cat((key, value + delta.to(value.dtype)), dim=-1)


def build_flow(args):
    """Load just the sparse-structure flow, keeping all pretrained weights frozen."""
    from inference import _trellis_class

    scale = _scale(args.rank, args.alpha)
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable for TRELLIS training. Check trellis.python.")
    _trellis_class(args)
    from trellis import models

    prefix = f"{expanduser(args.model).rstrip('/')}/ckpts/ss_flow_img_dit_L_16l8_fp16"
    flow = models.from_pretrained(prefix)
    if hasattr(flow, "convert_to_fp32"):
        flow.convert_to_fp32()
    flow.use_fp16, flow.dtype = False, torch.float32
    flow.to(device=args.device, dtype=torch.float32).requires_grad_(False)
    for attn, name, layer, rows in _projections(flow).values():
        setattr(attn, name, _LoRALinear(layer, rows, args.rank, scale))

    for block in flow.blocks:
        if hasattr(block, "use_checkpoint"):
            block.use_checkpoint = args.grad_ckpt
        elif args.grad_ckpt:
            from torch.utils.checkpoint import checkpoint

            block.forward = partial(checkpoint, block.forward, use_reentrant=False)
    return flow.train()


def flow_loss(flow, clean, cond, args, *, generator=None):
    """Velocity MSE per object. An explicit RNG selects validation without augmentation."""
    from train.g33_feat import TOKEN_SHAPE
    from train.shape_targets import LATENT_SHAPE

    if clean.ndim != 5 or not clean.shape[0] or clean.shape[1:] != LATENT_SHAPE:
        raise ValueError(f"Expected a batch of TRELLIS latents {LATENT_SHAPE}, got {clean.shape}")
    count, device = clean.shape[0], clean.device
    if cond.shape != (count, *TOKEN_SHAPE) or cond.device != device:
        raise ValueError(f"Expected {count} DINO token matrices {TOKEN_SHAPE} on {device}")
    if not clean.is_floating_point() or not cond.is_floating_point():
        raise ValueError("Flow latents and tokens must be floating point")
    clean, cond = clean.float(), cond.float()
    if not (torch.isfinite(clean).all() & torch.isfinite(cond).all()):
        raise ValueError("Non-finite flow latent or conditioning token")

    if generator is None:
        if not math.isfinite(args.tok_noise) or args.tok_noise < 0 or not 0 <= args.p_uncond <= 1:
            raise ValueError("Expected finite tok_noise >= 0 and 0 <= p_uncond <= 1")
        if args.tok_noise:
            rms = cond.detach().norm(dim=-1, keepdim=True) / math.sqrt(cond.shape[-1])
            cond = cond + torch.randn_like(cond) * (args.tok_noise * rms)
        drop = torch.rand(count, device=device) < args.p_uncond
        cond = cond.masked_fill(drop[:, None, None], 0)

    # A CPU validation generator works for every accelerator and leaves training RNG untouched.
    rng_device = device if generator is None else generator.device
    times = (torch.randn(count, device=rng_device, generator=generator) + 1).sigmoid().to(device)
    noise = torch.randn(clean.shape, device=rng_device, generator=generator).to(device)
    t = times.view(count, 1, 1, 1, 1)
    sigma = 1e-5
    noisy = (1 - t) * clean + (sigma + (1 - sigma) * t) * noise
    amp = device.type == "cuda" and args.bf16 and torch.cuda.is_bf16_supported()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        prediction = flow(noisy, times * 1000, cond)
    if prediction.shape != clean.shape:
        raise ValueError(f"Expected flow output {clean.shape}, got {prediction.shape}")
    target = (1 - sigma) * noise - clean
    losses = (prediction.float() - target).square().flatten(1).mean(1)
    if not torch.isfinite(losses).all():
        raise ValueError("Non-finite TRELLIS velocity loss")
    return losses


def _adapters(flow):
    params = {
        name: p for name, p in flow.named_parameters() if name.endswith((".lora_A", ".lora_B"))
    }
    if not params:
        raise ValueError("No Q/V LoRA adapters in this flow")
    return params


def _validate_state(state, shapes):
    if not isinstance(state, Mapping) or set(state) != set(shapes):
        raise ValueError("LoRA keys do not match the TRELLIS flow")
    for name, shape in shapes.items():
        tensor = state[name]
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.shape != shape
            or not tensor.is_floating_point()
            or not torch.isfinite(tensor.float()).all()
        ):
            raise ValueError(f"Expected finite LoRA tensor {name} with shape {tuple(shape)}")


def adapter_state(flow):
    """Snapshot only the factors. Never include the frozen TRELLIS trunk."""
    return {k: p.detach().to("cpu", copy=True) for k, p in _adapters(flow).items()}


@torch.no_grad()
def load_adapter_state(flow, state):
    """Restore in place to preserve optimizer parameter references."""
    params = _adapters(flow)
    _validate_state(state, {name: p.shape for name, p in params.items()})
    for name, p in params.items():
        p.copy_(state[name])


@torch.no_grad()
def apply_adapters(base_flow, state, rank, alpha):
    """Merge once into a fresh pipeline, keeping K and all biases bit-for-bit intact."""
    scale = _scale(rank, alpha)
    layers = _projections(base_flow)
    shapes = {}
    for name, (_, _, layer, rows) in layers.items():
        shapes[f"{name}.lora_A"] = (rank, layer.in_features)
        shapes[f"{name}.lora_B"] = (rows, rank)
    _validate_state(state, shapes)
    for name, (_, _, layer, rows) in layers.items():
        # Work in fp32, one projection at a time, then round once to the pipeline dtype.
        weight = layer.weight[-rows:]
        a = state[f"{name}.lora_A"].to(weight.device, torch.float32)
        b = state[f"{name}.lora_B"].to(weight.device, torch.float32)
        merged = torch.addmm(weight.float(), b, a, alpha=scale).to(weight.dtype)
        if not torch.isfinite(merged).all():
            raise ValueError(f"Non-finite weights after LoRA merge in {name}")
        weight.copy_(merged)
    base_flow._roi_lora_merged = True
    return base_flow
