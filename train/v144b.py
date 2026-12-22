"""V14-4B: joint ROI, text-semantic and global–local DINO decoding."""

from __future__ import annotations

import math

from torch import nn

from train.clip_block import CLIPTail
from train.v4_decoder import ROITokenDecoder
from train.v143 import _Branch


def validate_network(net):
    """Require the text-only architecture in training and prediction bundles."""
    if not isinstance(net, dict) or set(net) != {
        "width",
        "adapter_dim",
        "n_subjects",
        "clip_dim",
        "clip_spec",
    }:
        raise ValueError("Invalid V14-4B architecture")
    for key in ("width", "adapter_dim", "n_subjects", "clip_dim"):
        if type(net[key]) is not int or net[key] < (2 if key in ("width", "clip_dim") else 1):
            raise ValueError(f"Invalid V14-4B {key}")

    spec = net["clip_spec"]
    required = {"width", "heads", "out_dim", "rank", "causal"}
    if not isinstance(spec, dict) or not required <= set(spec) <= required | {"eps"}:
        raise ValueError("V14-4B requires a single CLIP text block")
    eps = spec.get("eps", 1e-5)
    if (
        spec["causal"] is not True
        or any(type(spec[k]) is not int or spec[k] < 1 for k in required - {"causal"})
        or spec["width"] % spec["heads"]
        or spec["rank"] > spec["width"]
        or spec["out_dim"] != net["clip_dim"]
        or type(eps) not in (int, float)
        or not math.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("Incompatible V14-4B CLIP text block")


class SemanticModulation(nn.Module):
    """Use the semantic vector to scale and shift every global query channel."""

    def __init__(self, clip_dim, width):
        super().__init__()
        self.modulation = nn.Sequential(nn.LayerNorm(clip_dim), nn.Linear(clip_dim, 2 * width))

    def forward(self, global_tokens, semantic):
        gain, offset = self.modulation(semantic).unsqueeze(1).chunk(2, dim=-1)
        return global_tokens * (1 + gain) + offset


class SemanticDecoder(ROITokenDecoder):
    """Train all geometry layers from step one. Only text Q/V LoRA adapts CLIP."""

    def __init__(self, bank_h, bank_ok, *, tail=None, **net):
        validate_network(net)
        width, spec = net["width"], net["clip_spec"]
        # Disable both legacy heads and both two-vector conditioning projections.
        super().__init__(
            bank_h,
            bank_ok,
            width=width,
            adapter_dim=net["adapter_dim"],
            clip_dim=None,
            n_subjects=net["n_subjects"],
        )
        if tail is None:
            # The saved state_dict includes all text weights, even the frozen ones.
            tail = CLIPTail(**spec)
        elif (
            not isinstance(tail, CLIPTail)
            or not tail.causal
            or tail.width != spec["width"]
            or tail.heads != spec["heads"]
            or tail.out_dim != spec["out_dim"]
            or tail.q_lora[0].out_features != spec["rank"]
            or tail.ln_1.eps != spec.get("eps", 1e-5)
        ):
            raise ValueError("Supplied V14-4B text weights and metadata differ")
        self.semantic_branch = _Branch(width, 1, tail)
        self.semantic_modulation = SemanticModulation(net["clip_dim"], width)

    def forward(self, queries, subject_ids, excluded=None, *, drop_roi=None):
        roi, profiles, dropped = self._roi_memory(queries, subject_ids, excluded, drop_roi=drop_roi)
        _, semantic, sem_attn, _ = self.semantic_branch(roi, dropped)
        global_tokens, global_attn = self.global_readout(roi, None, dropped)
        patches, patch_attn = self.patch_readout(roi, None, dropped)
        # With a single semantic slot, attention over that slot would be constant.
        # Patches receive semantic context via the existing global-to-local exchange.
        global_tokens = self.semantic_modulation(global_tokens, semantic)
        for block in self.blocks:
            global_tokens, patches = block(global_tokens, patches)
        return {
            "tokens": self.head(global_tokens, patches),
            "semantic": semantic,
            "sem_attn": sem_attn,
            "global_attn": global_attn,
            "patch_attn": patch_attn,
            "profiles": profiles,
        }
