"""V14. Fuse G33 content with peer contrast, then jointly decode global and local DINO features."""

from __future__ import annotations

from math import gcd, isqrt

import torch
from torch import nn
from torch.nn import functional as F

from train.g33_feat import TOKEN_SHAPE
from train.roi_bank import FixedROIBank
from train.roi_masks import N_ROIS

GLOBAL = 5  # CLS and four registers
PATCHES = TOKEN_SHAPE[0] - GLOBAL
CHANNELS = TOKEN_SHAPE[1]
GRID = isqrt(PATCHES)
if GRID**2 != PATCHES:
    raise ValueError("DINO patches must form a square grid")


def _roi_weights(logits, dropped):
    """Normalize over available ROIs for CLIP pooling."""
    logits = logits.float()
    if dropped is not None:
        logits = logits.masked_fill(dropped, -torch.inf)
    return logits.softmax(dim=-1)


class _QueryAdapter(nn.Module):
    """Independent low-rank residuals per ROI, shared across subjects."""

    def __init__(self, channels, bottleneck):
        super().__init__()
        self.down = nn.Parameter(torch.randn(N_ROIS, channels, bottleneck) / channels**0.5)
        # A small nonzero residual lets both projections learn from the first update.
        self.up = nn.Parameter(0.01 * torch.randn(N_ROIS, bottleneck, channels) / bottleneck**0.5)

    def forward(self, queries):
        h = torch.bmm(queries.transpose(0, 1), self.down)
        delta = torch.bmm(F.gelu(h), self.up).transpose(0, 1)
        return queries + delta.float()


class _CLIPReadout(nn.Module):
    """Pool ROIs with a branch-specific score and predict a unit CLIP embedding."""

    def __init__(self, width, clip_dim):
        super().__init__()
        self.score = nn.Linear(width, 1, bias=False)
        self.project = nn.Linear(width, clip_dim)

    def forward(self, memory, dropped):
        weights = _roi_weights(self.score(memory).squeeze(-1), dropped)
        pooled = (weights.unsqueeze(-1) * memory).sum(dim=1)
        return F.normalize(self.project(pooled).float(), dim=-1, eps=1e-6), weights


class _ROIFusion(nn.Module):
    """Keep the stimulus response even when all peer similarity matrices agree."""

    def __init__(self, channels, refs, width):
        super().__init__()
        self.content = nn.Sequential(
            nn.LayerNorm(channels), nn.Linear(channels, width), nn.GELU(), nn.Linear(width, width)
        )
        self.profile = nn.Sequential(nn.Linear(refs, width), nn.GELU(), nn.LayerNorm(width))
        self.fuse = nn.Sequential(
            nn.Linear(3 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )
        self.position = nn.Parameter(0.02 * torch.randn(1, N_ROIS, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, adapted, profiles):
        # Per-ROI RMS preserves exact zeros in excluded reference columns.
        scale = torch.rsqrt(profiles.square().mean(-1, keepdim=True).clamp_min(1e-12))
        c = self.content(adapted)
        p = self.profile(profiles * scale)
        update = self.fuse(torch.cat((c, p, c * p), dim=-1))
        return self.norm(c + update + self.position)


def _attention(width):
    # Eight heads at the default width. Small custom widths must also divide evenly.
    return nn.MultiheadAttention(width, gcd(width, 8), batch_first=True, bias=False)


class _ROIReadout(nn.Module):
    """Read the same six ROI tokens at each position. Export head-averaged ROI attention."""

    def __init__(self, width, clip_dim, count):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(count, width))
        self.cross = _attention(width)
        if clip_dim is not None:
            self.condition = nn.Linear(2 * clip_dim, 2 * width, bias=False)

    def forward(self, memory, clip_signal, dropped):
        queries = self.queries.unsqueeze(0).expand(memory.size(0), -1, -1)
        mask = None if dropped is None else dropped.expand(memory.size(0), -1)
        context, weights = self.cross(queries, memory, memory, key_padding_mask=mask)
        if clip_signal is None:
            hidden = queries + context
        else:
            gain, offset = self.condition(clip_signal).unsqueeze(1).chunk(2, dim=-1)
            hidden = queries * (1 + gain) + context + offset
        return hidden, weights.float()


def _ffn(width):
    return nn.Sequential(
        nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
    )


class _GlobalLocalBlock(nn.Module):
    """Exchange information via six global slots and local 2D neighbors, never P×P attention."""

    def __init__(self, width):
        super().__init__()
        self.global_norm = nn.LayerNorm(width)
        self.global_self = _attention(width)
        self.spatial_norm = nn.LayerNorm(width)
        self.spatial = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, groups=width),
            nn.GELU(),
            nn.Conv2d(width, width, 1),
        )
        self.global_query = nn.LayerNorm(width)
        self.patch_norm = nn.LayerNorm(width)
        self.from_patches = _attention(width)
        self.global_memory = nn.LayerNorm(width)
        self.from_global = _attention(width)
        self.global_ffn = _ffn(width)
        self.patch_ffn = _ffn(width)

    def forward(self, global_tokens, patches):
        g = self.global_norm(global_tokens)
        global_tokens = global_tokens + self.global_self(g, g, g, need_weights=False)[0]

        # Row-major order exactly matches the ViT-L/14 patch grid.
        b, _, d = patches.shape
        grid = self.spatial_norm(patches).transpose(1, 2).reshape(b, d, GRID, GRID)
        patches = patches + self.spatial(grid).flatten(2).transpose(1, 2)
        local = self.patch_norm(patches)
        global_tokens = (
            global_tokens
            + self.from_patches(self.global_query(global_tokens), local, local, need_weights=False)[
                0
            ]
        )
        g = self.global_memory(global_tokens)
        patches = patches + self.from_global(local, g, g, need_weights=False)[0]
        return global_tokens + self.global_ffn(global_tokens), patches + self.patch_ffn(patches)


class _DINOHead(nn.Module):
    """Project after global/local exchange. The sixth global vector is not a TRELLIS token."""

    def __init__(self, width):
        super().__init__()
        self.global_out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, CHANNELS))
        # Nonlinear expansion lifts the old width-1 linear subspace constraint.
        self.patch_out = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 3 * width),
            nn.GELU(),
            nn.Linear(3 * width, CHANNELS, bias=False),
        )

    def forward(self, global_tokens, patches):
        global_and_mean = self.global_out(global_tokens).float()
        residual = self.patch_out(patches).float()
        residual = residual - residual.mean(dim=1, keepdim=True)
        return torch.cat(
            (global_and_mean[:, :GLOBAL], global_and_mean[:, GLOBAL:] + residual), dim=1
        )


class ROITokenDecoder(nn.Module):
    """Adapt raw ROI responses before self-excluded, differentiable Bank matching.

    Bank rows are indexed by all S subjects, including any comparison-only
    peers. Supply the same ordered training Bank on reload. It is excluded
    from state_dict because it is fixed and verified separately by the pipeline.
    Set clip_dim=None for C-2 to omit both CLIP heads and their projections.
    """

    def __init__(self, bank_h, bank_ok, *, width=256, adapter_dim=32, clip_dim=1024, n_subjects=3):
        super().__init__()
        if any(type(v) is not int or v < 1 for v in (width, adapter_dim, n_subjects)):
            raise ValueError("Width, adapter_dim and n_subjects must be positive integers")
        if width < 2 or (clip_dim is not None and (type(clip_dim) is not int or clip_dim < 2)):
            raise ValueError("Use width >= 2 and either clip_dim=None or an integer clip_dim >= 2")
        if (
            not isinstance(bank_h, torch.Tensor)
            or bank_h.ndim != 4
            or bank_h.size(0) != n_subjects
            or bank_h.size(2) != N_ROIS
        ):
            raise ValueError(f"Expected Bank [n_subjects,K,{N_ROIS},D] including all peers")
        self.n_subjects, self.n_refs, _, self.channels = bank_h.shape
        self.width, self.clip_dim = width, clip_dim
        self.bank = FixedROIBank(bank_h, bank_ok)
        self.adapter = _QueryAdapter(self.channels, adapter_dim)
        self.fusion = _ROIFusion(self.channels, self.n_refs, width)
        self.subject_film = nn.Parameter(torch.zeros(n_subjects, N_ROIS, 2 * width))
        if clip_dim is not None:
            self.semantic_branch = _CLIPReadout(width, clip_dim)
            self.appearance_branch = _CLIPReadout(width, clip_dim)
        self.global_readout = _ROIReadout(width, clip_dim, GLOBAL + 1)
        self.patch_readout = _ROIReadout(width, clip_dim, PATCHES)
        self.blocks = nn.ModuleList(_GlobalLocalBlock(width) for _ in range(2))
        self.head = _DINOHead(width)

    def _roi_memory(self, queries, subject_ids, excluded=None, *, drop_roi=None):
        """Use [B,6,D] queries, Bank subject IDs [B] and reference IDs [B].

        Set excluded to the current object's Bank column for each training
        example. For unseen UIDs use -1 or omit excluded. drop_roi is a zero-based
        ROI index for a leave-one-region-out evaluation, with all active attention
        distributions renormalized. The last global query predicts the patch mean.
        """
        if (
            not isinstance(queries, torch.Tensor)
            or queries.ndim != 3
            or queries.shape[1:] != (N_ROIS, self.channels)
            or not queries.is_floating_point()
        ):
            raise ValueError(f"Expected floating queries [B,{N_ROIS},{self.channels}]")
        if drop_roi is not None and (type(drop_roi) is not int or not 0 <= drop_roi < N_ROIS):
            raise ValueError(f"drop_roi must be an integer in [0,{N_ROIS}) or None")
        adapted = self.adapter(queries.float())
        profiles = self.bank(adapted, subject_ids, excluded)
        dropped = None
        if drop_roi is not None:
            dropped = torch.arange(N_ROIS, device=queries.device) == drop_roi
            adapted = adapted.masked_fill(dropped[:, None], 0)
            profiles = profiles.masked_fill(dropped[:, None], 0)

        memory = self.fusion(adapted, profiles)
        gain, offset = self.subject_film.index_select(0, subject_ids).chunk(2, dim=-1)
        memory = memory * (1 + gain) + offset
        if dropped is not None:
            # Also suppress the ROI position, projection biases and subject offsets.
            memory = memory.masked_fill(dropped[:, None], 0)
        return memory, profiles, dropped

    def forward(self, queries, subject_ids, excluded=None, *, drop_roi=None):
        memory, profiles, dropped = self._roi_memory(
            queries, subject_ids, excluded, drop_roi=drop_roi
        )
        clip_signal = None
        auxiliary = {}
        if self.clip_dim is not None:
            semantic, sem_attn = self.semantic_branch(memory, dropped)
            appearance, app_attn = self.appearance_branch(memory, dropped)
            # Restore unit coordinate scale after CLIP vector normalization.
            clip_signal = torch.cat((semantic, appearance), dim=-1) * self.clip_dim**0.5
            auxiliary = {
                "semantic": semantic,
                "appearance": appearance,
                "sem_attn": sem_attn,
                "app_attn": app_attn,
            }
        global_tokens, global_attn = self.global_readout(memory, clip_signal, dropped)
        patches, patch_attn = self.patch_readout(memory, clip_signal, dropped)
        for block in self.blocks:
            global_tokens, patches = block(global_tokens, patches)
        return {
            "tokens": self.head(global_tokens, patches),
            **auxiliary,
            "global_attn": global_attn,
            "patch_attn": patch_attn,
            "profiles": profiles,
        }


def branch_losses(prediction, target):
    """Per-example FP32 MSEs for the six global/mean vectors and centered patches."""
    if (
        prediction.ndim != 3
        or prediction.shape[1:] != TOKEN_SHAPE
        or target.shape != prediction.shape
    ):
        raise ValueError(f"Expected matching [B,{TOKEN_SHAPE[0]},{CHANNELS}] prediction and target")
    error = prediction.float() - target.float()
    patch_error = error[:, GLOBAL:]
    mean_error = patch_error.mean(1, keepdim=True)
    global_and_mean = torch.cat((error[:, :GLOBAL], mean_error), dim=1)
    return global_and_mean.square().mean((1, 2)), (patch_error - mean_error).square().mean((1, 2))
