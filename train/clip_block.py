"""Fixed CLIP category prototypes and optional final text block for semantic queries."""

from __future__ import annotations

import math
from itertools import chain

import torch
from torch import nn
from torch.nn import functional as F


def _lora(width, rank):
    # Unit scale (alpha = rank). A zero up-projection preserves the base at step 0.
    adapter = nn.Sequential(nn.Linear(width, rank, bias=False), nn.Linear(rank, width, bias=False))
    nn.init.zeros_(adapter[1].weight)
    return adapter


class CLIPTail(nn.Module):
    """One pre-norm transformer block, final normalization and shared-space projection.

    Supply the semantic query *after* context tokens for causal attention. The
    input and output are batch-first. Pooling and normalization of CLIP targets
    belong to the caller. A checkpoint contains all weights, including the base.
    """

    def __init__(self, width, heads, out_dim, rank, causal, eps=1e-5):
        super().__init__()
        if (
            any(type(i) is not int or i < 1 for i in (width, heads, out_dim, rank))
            or width % heads
            or rank > width
            or type(causal) is not bool
            or type(eps) not in (float, int)
            or not math.isfinite(eps)
            or eps <= 0
        ):
            raise ValueError("Invalid CLIP block dimensions, rank, mask or normalization epsilon")
        self.width, self.out_dim = width, out_dim
        self.heads, self.causal = heads, causal
        self.ln_1 = nn.LayerNorm(width, eps=eps)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ln_2 = nn.LayerNorm(width, eps=eps)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.final_norm = nn.LayerNorm(width, eps=eps)
        self.proj = nn.Linear(width, out_dim, bias=False)
        self.requires_grad_(False)
        self.q_lora = _lora(width, rank)
        self.v_lora = _lora(width, rank)

    def lora_parameters(self):
        return chain(self.q_lora.parameters(), self.v_lora.parameters())

    def forward(self, tokens):
        batch, length, width = tokens.shape

        def split_heads(x):
            return x.reshape(batch, length, self.heads, width // self.heads).transpose(1, 2)

        x = self.ln_1(tokens)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        context = F.scaled_dot_product_attention(
            split_heads(q + self.q_lora(x)),
            split_heads(k),
            split_heads(v + self.v_lora(x)),
            is_causal=self.causal,
        )
        hidden = tokens + self.out(context.transpose(1, 2).reshape(batch, length, width))
        hidden = hidden + self.mlp(self.ln_2(hidden))
        return self.proj(self.final_norm(hidden))


@torch.no_grad()
def _extract(tower, rank, causal):
    block = tower.transformer.resblocks[-1]
    attn = block.attn
    norm = tower.ln_final if causal else tower.ln_post
    proj = tower.text_projection if causal else tower.proj
    if isinstance(proj, nn.Linear) and proj.bias is None:
        proj = proj.weight.T
    if not (
        isinstance(attn, nn.MultiheadAttention)
        and attn.in_proj_weight is not None
        and attn.in_proj_bias is not None
        and attn.bias_k is None
        and attn.bias_v is None
        and not attn.add_zero_attn
        and not attn.dropout
        and isinstance(block.ls_1, nn.Identity)
        and isinstance(block.ls_2, nn.Identity)
        and isinstance(block.mlp, nn.Sequential)
        and len(block.mlp) == 3
        and isinstance(block.mlp[1], nn.GELU)
        and block.mlp[1].approximate == "none"
        and block.mlp[0].out_features == 4 * attn.embed_dim
        and all(isinstance(m, nn.LayerNorm) for m in (block.ln_1, block.ln_2, norm))
        and norm.eps == block.ln_1.eps == block.ln_2.eps
        and torch.is_tensor(proj)
        and proj.ndim == 2
        and proj.size(0) == attn.embed_dim
    ):
        raise ValueError("Expected the standard ViT-H-14 OpenCLIP block and projection")
    spec = dict(
        width=attn.embed_dim,
        heads=attn.num_heads,
        out_dim=proj.size(1),
        rank=rank,
        causal=causal,
        eps=norm.eps,
    )
    tail = CLIPTail(**spec)
    tail.qkv.weight.copy_(attn.in_proj_weight)
    tail.qkv.bias.copy_(attn.in_proj_bias)
    tail.proj.weight.copy_(proj.T)
    for target, original in (
        (tail.ln_1, block.ln_1),
        (tail.out, attn.out_proj),
        (tail.ln_2, block.ln_2),
        (tail.mlp[0], block.mlp[0]),
        (tail.mlp[2], block.mlp[2]),
        (tail.final_norm, norm),
    ):
        target.load_state_dict(original.state_dict(), strict=True)
    if not all(torch.isfinite(p).all() for p in tail.parameters()):
        raise ValueError("Non-finite pretrained CLIP tail weights")
    return spec, tail


def _teacher(model_name, pretrained):
    """Build a frozen OpenCLIP model on CPU for first-time initialization only."""
    if not model_name or not pretrained:
        raise ValueError("Specify a pretrained OpenCLIP model")
    import open_clip

    return (
        open_clip.create_model(
            model_name,
            pretrained=str(pretrained),
            device="cpu",
            precision="fp32",
            require_pretrained=True,
        )
        .eval()
        .requires_grad_(False)
    )


def validate_text(text, classes, dim):
    """Require one unit-length prototype per category in the canonical order."""
    from preprocess import SYN

    if (
        type(dim) is not int
        or dim < 2
        or classes != SYN
        or not isinstance(text, torch.Tensor)
        or not text.is_floating_point()
        or text.shape != (len(SYN), dim)
        or not torch.allclose(text.float().norm(dim=-1), torch.ones(len(SYN)), atol=1e-4)
    ):
        raise ValueError("Invalid CLIP classes or text prototypes")


@torch.no_grad()
def _encode_prototypes(teacher, model_name, dim=None):
    import open_clip
    from preprocess import CLASSES, SYN

    prompts = [f"a 3D object of {CLASSES[s]}" for s in SYN]
    ids = open_clip.get_tokenizer(model_name)(prompts)
    vectors = teacher.encode_text(ids).float().cpu()
    if vectors.ndim != 2:
        raise ValueError("Expected a matrix of CLIP category vectors")
    text = F.normalize(vectors, dim=-1)
    validate_text(text, SYN, vectors.size(1) if dim is None else dim)
    return text


def load_prototypes(model_name, pretrained):
    """V14-9 uses the text tower once. Only unit-length category vectors survive."""
    return _encode_prototypes(_teacher(model_name, pretrained), model_name)


def load_text(model_name, pretrained, rank):
    """Use only the fixed category prompts and a copy of the final text block."""
    if type(rank) is not int or rank < 1:
        raise ValueError("Specify a positive LoRA rank")
    teacher = _teacher(model_name, pretrained)
    try:
        spec, tail = _extract(teacher, rank, causal=True)
    except (IndexError, TypeError, AttributeError) as exc:
        raise ValueError("Expected the standard OpenCLIP ViT-H-14 text tower") from exc
    return spec, tail, _encode_prototypes(teacher, model_name, spec["out_dim"])
