"""V4 readout of six ROI profiles into TRELLIS image conditioning tokens.

Token order matches the DINOv2 image conditioner: CLS, four registers and
37×37 patches. The two branches learn distinct components of the same target.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from train.roi_masks import N_ROIS

GLOBAL = 5
PATCHES = 37 * 37
CHANNELS = 1024
TOKEN_SHAPE = (GLOBAL + PATCHES, CHANNELS)


class _ROIReadout(nn.Module):
    """Each output query attends to six ROI vectors and receives a scale and shift."""

    def __init__(self, n_refs, width, count, *, spatial, n_subjects=0):
        super().__init__()
        self.spatial = spatial
        self.project = nn.Linear(n_refs, width)
        self.roi_position = nn.Parameter(torch.randn(1, N_ROIS, width) * 0.02)
        self.norm = nn.LayerNorm(width)
        # Each subject starts with the identity transform on every ROI.
        self.subject_film = (
            nn.Parameter(torch.zeros(n_subjects, N_ROIS, 2 * width)) if n_subjects else None
        )
        self.keys = nn.Linear(width, width, bias=False)
        self.queries = nn.Parameter(torch.randn(count, width))
        self.film = nn.Linear(width, 2 * width)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )
        # A shared bias would vanish when subtracting the spatial mean.
        self.output = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, CHANNELS, bias=not spatial)
        )

    def forward(self, profiles, subject_ids=None):
        memory = self.norm(F.gelu(self.project(profiles) + self.roi_position))
        if self.subject_film is not None:
            delta, bias = self.subject_film.index_select(0, subject_ids).chunk(2, dim=-1)
            memory = memory * (1 + delta) + bias
        # The only attention matrix is [batch, queries, ROIs].
        logits = self.queries @ self.keys(memory).transpose(1, 2)
        weights = (logits.float() * self.queries.size(-1) ** -0.5).softmax(dim=-1)
        scale, shift = (weights @ self.film(memory)).chunk(2, dim=-1)
        hidden = (1 + scale) * self.queries + shift
        tokens = self.output(hidden + self.ffn(hidden)).float()
        if self.spatial:
            tokens = tokens - tokens.mean(1, keepdim=True)
        return tokens


class ROITokenDecoder(nn.Module):
    """Map [batch, ROI, reference UID] to [batch, 1374, 1024] for V4.

    The semantic branch predicts the five global tokens and the mean patch
    vector. The appearance branch predicts local deviations with zero spatial
    mean. The mean and residual together reconstruct each patch token.

    For n_subjects > 0, subject_ids indexes the ordered subject list saved in
    the checkpoint. The two branches have independent per-ROI FiLM parameters.
    With n_subjects=0, the original single-subject checkpoint layout is preserved.
    """

    def __init__(self, n_refs, width=128, n_subjects=0):
        super().__init__()
        if not isinstance(n_refs, int) or n_refs < 2 or not isinstance(width, int) or width < 2:
            raise ValueError("V4 decoder requires integer n_refs >= 2 and width >= 2.")
        if type(n_subjects) is not int or n_subjects < 0:
            raise ValueError("n_subjects must be a nonnegative integer.")
        self.n_refs = n_refs
        self.width = width
        self.n_subjects = n_subjects
        self.semantic_branch = _ROIReadout(
            n_refs, width, GLOBAL + 1, spatial=False, n_subjects=n_subjects
        )
        self.appearance_branch = _ROIReadout(
            n_refs, width, PATCHES, spatial=True, n_subjects=n_subjects
        )

    def forward(self, profiles, subject_ids=None):
        if (
            profiles.ndim != 3
            or profiles.shape[1:] != (N_ROIS, self.n_refs)
            or not profiles.is_floating_point()
        ):
            raise ValueError(f"Expected floating profiles [B,{N_ROIS},{self.n_refs}]")
        if self.n_subjects:
            if (
                not isinstance(subject_ids, torch.Tensor)
                or subject_ids.dtype != torch.long
                or subject_ids.shape != (profiles.size(0),)
                or subject_ids.device != profiles.device
            ):
                raise ValueError("Expected subject_ids as torch.long [B] on the profiles device.")
            if ((subject_ids < 0) | (subject_ids >= self.n_subjects)).any():
                raise ValueError(f"subject_ids must be in [0, {self.n_subjects}).")
        elif subject_ids is not None:
            raise ValueError("subject_ids require a shared V4 decoder with n_subjects > 0.")
        # Normalize each ROI separately and keep self-excluded coordinates zero.
        p = profiles.float()
        p = p * torch.rsqrt(p.square().mean(-1, keepdim=True).clamp_min(1e-12))
        global_and_mean = self.semantic_branch(p, subject_ids)
        residual = self.appearance_branch(p, subject_ids)
        return torch.cat(
            (global_and_mean[:, :GLOBAL], global_and_mean[:, GLOBAL:] + residual), dim=1
        )


def branch_losses(prediction, target, *, per_sample=False):
    """FP32 MSEs for global vectors and centered patches, optionally per example."""
    if (
        prediction.ndim != 3
        or prediction.shape[1:] != TOKEN_SHAPE
        or target.shape != prediction.shape
    ):
        raise ValueError("Expected matching [B,1374,1024] prediction and target.")
    # Centering the error is equivalent to subtracting the two centered fields.
    error = prediction.float() - target.float()
    patch_error = error[:, GLOBAL:]
    mean_error = patch_error.mean(1, keepdim=True)
    axes = (1, 2) if per_sample else None
    semantic = torch.cat((error[:, :GLOBAL], mean_error), dim=1).square().mean(dim=axes)
    appearance = (patch_error - mean_error).square().mean(dim=axes)
    return semantic, appearance
