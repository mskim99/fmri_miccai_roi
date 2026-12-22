"""Standalone ROI-Prism V14-3. No weights from earlier fMRI decoders are needed."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from train.clip_block import CLIPTail
from train.v4_decoder import ROITokenDecoder, _attention

PHASES = ("branch", "geometry", "joint")


def phase_at(step, network):
    """The schedule is absolute. Extending a run only extends joint tuning."""
    if step <= network["branch_steps"]:
        return "branch"
    if step <= network["branch_steps"] + network["geometry_steps"]:
        return "geometry"
    return "joint"


def validate_network(net):
    """Validate the self-contained architecture before constructing large layers."""
    if not isinstance(net, dict) or set(net) != {
        "width",
        "adapter_dim",
        "n_subjects",
        "clip_dim",
        "clip_spec",
        "decoder_rank",
        "branch_steps",
        "geometry_steps",
    }:
        raise ValueError("Invalid V14-3 architecture")
    for key in net.keys() - {"clip_spec"}:
        if type(net[key]) is not int or net[key] < 1:
            raise ValueError(f"Invalid V14-3 {key}")
    if min(net["width"], net["clip_dim"]) < 2 or net["decoder_rank"] > net["width"]:
        raise ValueError("Invalid V14-3 width or decoder rank")
    spec = net["clip_spec"]
    if not isinstance(spec, dict) or set(spec) != {"text", "vision"}:
        raise ValueError("Missing pretrained CLIP block metadata")
    for name, cfg in spec.items():
        if (
            not isinstance(cfg, dict)
            or cfg.get("out_dim") != net["clip_dim"]
            or cfg.get("causal") is not (name == "text")
            or any(type(cfg.get(k)) is not int or cfg[k] < 1 for k in ("width", "rank", "heads"))
            or cfg["rank"] > cfg["width"]
            or cfg["width"] % cfg["heads"]
        ):
            raise ValueError(f"Incompatible {name} CLIP block")


class _Branch(nn.Module):
    """ROI queries aligned to a frozen pretrained last block with trainable Q/V LoRA."""

    def __init__(self, width, count, tail):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(count, width) * 0.02)
        self.read = _attention(width)
        self.to_clip = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, tail.width))
        self.tail = tail
        self.pool = nn.Linear(tail.out_dim, 1, bias=False) if count > 1 else None

    def forward(self, memory, dropped):
        q = self.queries.unsqueeze(0).expand(memory.size(0), -1, -1)
        mask = None if dropped is None else dropped.expand(memory.size(0), -1)
        h, attn = self.read(q, memory, memory, key_padding_mask=mask)
        h = h + q
        if self.pool is None:
            # A lone text token has constant self-attention. Put the surviving ROI
            # context before the semantic query, which can see it under a causal mask.
            prefix = memory if dropped is None else memory[:, ~dropped]
            h = torch.cat((prefix, h), dim=1)
        projected = self.tail(self.to_clip(h))[:, -q.size(1) :].float()
        if self.pool is None:
            weights = projected.new_ones((len(projected), 1))
        else:
            weights = self.pool(projected).squeeze(-1).float().softmax(-1)
        tokens = F.normalize(projected, dim=-1, eps=1e-6)
        pooled = F.normalize((weights.unsqueeze(-1) * tokens).sum(1), dim=-1, eps=1e-6)
        return tokens, pooled, (attn.float() * weights.unsqueeze(-1)).sum(1), attn.float()


class _QVDelta(nn.Module):
    """Low-rank Q/V updates for a packed PyTorch attention weight. Keep K fixed."""

    def __init__(self, width, rank):
        super().__init__()
        self.down = nn.Parameter(torch.randn(2, rank, width) / width**0.5)
        self.up = nn.Parameter(torch.zeros(2, width, rank))

    def forward(self, weight):
        # Avoid autocast downcasting the base parameter under mixed precision.
        with torch.autocast(device_type=weight.device.type, enabled=False):
            q, v = torch.bmm(self.up, self.down).unbind(0)
            return weight + torch.cat((q, torch.zeros_like(q), v), dim=0)


class _FactorResidual(nn.Module):
    """Read the five factor slots separately from the original six ROI slots."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.cross = _attention(width)

    def forward(self, x, factors):
        update, attn = self.cross(self.norm(x), factors, factors)
        return x + update, attn.float()


class IndependentDecoder(ROITokenDecoder):
    """Keep G33 and the V14 architecture, initialize the geometry decoder locally."""

    def __init__(self, bank_h, bank_ok, *, tails=None, **net):
        validate_network(net)
        width, dim, spec = net["width"], net["clip_dim"], net["clip_spec"]
        # Omit the legacy two-vector FiLM conditioning. Five separate tokens
        # are preserved up to both spatial and global decoder readouts.
        super().__init__(
            bank_h,
            bank_ok,
            width=width,
            adapter_dim=net["adapter_dim"],
            clip_dim=None,
            n_subjects=net["n_subjects"],
        )
        if tails is None:
            tails = tuple(CLIPTail(**spec[k]) for k in ("text", "vision"))
        self.semantic_branch = _Branch(width, 1, tails[0])
        self.appearance_branch = _Branch(width, 4, tails[1])
        self.factor_project = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width))
        self.factor_positions = nn.Parameter(torch.randn(1, 5, width) * 0.02)
        self.global_factor = _FactorResidual(width)
        self.patch_factor = _FactorResidual(width)
        for block in self.blocks:
            for attn in (block.from_global, block.from_patches):
                parametrize.register_parametrization(
                    attn, "in_proj_weight", _QVDelta(width, net["decoder_rank"])
                )
        self.phase = None
        # CLIPTail exposes only LoRA parameters as trainable. Keep this list
        # separate so set_phase never unfreezes any original OpenCLIP parameters.
        self._eligible = frozenset(name for name, p in self.named_parameters() if p.requires_grad)

    def optim_parameters(self):
        # A single stable parameter order preserves Adam state across boundaries.
        return [p for n, p in self.named_parameters() if n in self._eligible]

    def set_phase(self, phase):
        if phase not in PHASES:
            raise ValueError(f"Unknown V14-3 training phase {phase}")
        self.phase = phase
        for name, param in self.named_parameters():
            branch = name.startswith(
                ("adapter.", "fusion.", "subject_film", "semantic_branch.", "appearance_branch.")
            )
            delta = ".parametrizations.in_proj_weight.0." in name
            bridge = name.startswith(
                ("factor_", "global_factor.", "patch_factor.", "global_readout.queries")
            )
            active = {
                "branch": branch,
                "geometry": not branch and not delta,
                "joint": branch or delta or bridge,
            }[phase]
            param.requires_grad_(active and name in self._eligible)

    def encode(self, queries, subject_ids, excluded=None, *, drop_roi=None):
        roi, profiles, dropped = self._roi_memory(queries, subject_ids, excluded, drop_roi=drop_roi)
        st, semantic, sem_attn, _ = self.semantic_branch(roi, dropped)
        at, appearance, app_attn, app_slots = self.appearance_branch(roi, dropped)
        return dict(
            roi=roi,
            factors=torch.cat((st, at), dim=1),
            dropped=dropped,
            semantic=semantic,
            appearance=appearance,
            profiles=profiles,
            sem_attn=sem_attn,
            app_attn=app_attn,
            app_slot_attn=app_slots,
        )

    def decode(self, roi, factors, dropped=None):
        factors = self.factor_project(factors) + self.factor_positions
        g, ga = self.global_readout(roi, None, dropped)
        p, pa = self.patch_readout(roi, None, dropped)
        g, gf = self.global_factor(g, factors)
        p, pf = self.patch_factor(p, factors)
        for block in self.blocks:
            g, p = block(g, p)
        return dict(
            tokens=self.head(g, p),
            global_attn=ga,
            patch_attn=pa,
            global_factor_attn=gf,
            patch_factor_attn=pf,
        )

    def forward(self, queries, subject_ids, excluded=None, *, drop_roi=None):
        enc = self.encode(queries, subject_ids, excluded, drop_roi=drop_roi)
        if self.phase != "branch":
            enc.update(self.decode(enc["roi"], enc["factors"], enc["dropped"]))
        return enc
