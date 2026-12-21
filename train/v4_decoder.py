"""Decode DINOv2 conditioning from ROI profiles.

C-2 reads each position directly from ROI memory. C and C+D also modulate
the readouts with two CLIP embeddings predicted from the same ROI memory.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from train.g33_feat import TOKEN_SHAPE
from train.roi_bank import FixedROIBank
from train.roi_masks import N_ROIS

GLOBAL = 5  # CLS and four registers
PATCHES = TOKEN_SHAPE[0] - GLOBAL
CHANNELS = TOKEN_SHAPE[1]


def _roi_weights(logits, dropped):
    """Normalize over available ROIs for pooled and position-specific queries."""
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


class _ROIReadout(nn.Module):
    """Attend to ROI memory, optionally adding shared CLIP modulation per image."""

    def __init__(self, width, clip_dim, count, *, spatial):
        super().__init__()
        self.spatial = spatial
        self.queries = nn.Parameter(torch.randn(count, width))
        self.keys = nn.Linear(width, width, bias=False)
        self.film = nn.Linear(width, 2 * width)
        if clip_dim is not None:
            self.condition = nn.Linear(2 * clip_dim, 2 * width, bias=False)
        self.refine = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )
        # A shared output bias would cancel when centering the patch residuals.
        self.output = nn.Sequential(
            nn.LayerNorm(width, elementwise_affine=False),
            nn.Linear(width, CHANNELS, bias=not spatial),
        )

    def forward(self, memory, clip_signal, dropped):
        logits = self.queries @ self.keys(memory).transpose(1, 2)
        weights = _roi_weights(logits.float() * self.queries.size(-1) ** -0.5, dropped)
        values = self.film(memory)
        if clip_signal is not None:
            # ROI weights sum to one. Add the image-wide term on the six ROI rows
            # before pooling to avoid broadcasting it over the full patch grid.
            values = values + self.condition(clip_signal).unsqueeze(1)
        gain, offset = (weights @ values).chunk(2, dim=-1)
        h = self.queries * (1 + gain) + offset
        result = self.output(h + self.refine(h)).float()
        if self.spatial:
            result = result - result.mean(1, keepdim=True)
        return result, weights


class ROITokenDecoder(nn.Module):
    """Adapt raw ROI responses before self-excluded, differentiable Bank matching.

    Bank rows are indexed by all S subjects, including any comparison-only
    peers. Supply the same ordered training Bank on reload. It is excluded
    from state_dict because it is fixed and verified separately by the pipeline.
    Set clip_dim=None for C-2 to omit both CLIP heads and their projections.
    """

    def __init__(self, bank_h, bank_ok, *, width=128, adapter_dim=32, clip_dim=1024, n_subjects=3):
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
        self.project = nn.Linear(self.n_refs, width)
        self.roi_position = nn.Parameter(0.02 * torch.randn(1, N_ROIS, width))
        self.norm = nn.LayerNorm(width)
        self.subject_film = nn.Parameter(torch.zeros(n_subjects, N_ROIS, 2 * width))
        if clip_dim is not None:
            self.semantic_branch = _CLIPReadout(width, clip_dim)
            self.appearance_branch = _CLIPReadout(width, clip_dim)
        self.global_readout = _ROIReadout(width, clip_dim, GLOBAL + 1, spatial=False)
        self.patch_readout = _ROIReadout(width, clip_dim, PATCHES, spatial=True)

    def forward(self, queries, subject_ids, excluded=None, *, drop_roi=None):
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
            profiles = profiles.masked_fill(dropped[:, None], 0)

        # Normalize within ROIs so masked reference columns stay exactly zero.
        p = profiles * torch.rsqrt(profiles.square().mean(-1, keepdim=True).clamp_min(1e-12))
        memory = self.norm(F.gelu(self.project(p) + self.roi_position))
        gain, offset = self.subject_film.index_select(0, subject_ids).chunk(2, dim=-1)
        memory = memory * (1 + gain) + offset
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
        global_and_mean, global_attn = self.global_readout(memory, clip_signal, dropped)
        residual, patch_attn = self.patch_readout(memory, clip_signal, dropped)
        patches = global_and_mean[:, GLOBAL:] + residual
        return {
            "tokens": torch.cat((global_and_mean[:, :GLOBAL], patches), dim=1),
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
