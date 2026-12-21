"""Differentiable ROI matching against a fixed, training-only G33 Bank."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _center_unit(x):
    return F.normalize(x - x.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)


class FixedROIBank(nn.Module):
    """Compare a learned query to aligned training references and contrast peers.

    The same weight vector is applied to the subject's and each peer's similarity
    matrix. For one subject only, the profile uses its own similarity matrix.
    Both axes exclude the current training UID and any non-shared references.
    """

    @torch.no_grad()
    def __init__(self, bank_h, bank_ok, *, max_gram_bytes=256 * 1024**2):
        super().__init__()
        if (
            not isinstance(bank_h, torch.Tensor)
            or bank_h.ndim != 4
            or not bank_h.is_floating_point()
        ):
            raise ValueError("Expected a floating Bank [S,K,R,D]")
        s, k, r, d = bank_h.shape
        if s < 1 or r < 1 or d < 2:
            raise ValueError("Expected nonempty subjects and ROIs and at least two channels")
        if (
            not isinstance(bank_ok, torch.Tensor)
            or bank_ok.shape != (s, k)
            or bank_ok.dtype != torch.bool
            or bank_ok.device != bank_h.device
        ):
            raise ValueError("Expected boolean bank_ok [S,K] on the Bank device")
        common = bank_ok.all(dim=0)
        minimum = 3 if s > 1 else 2
        if common.count_nonzero() < minimum:
            raise ValueError(f"Expected at least {minimum} shared training references")
        # Arrange S,R,K,D in that order for batched GEMMs. No Bank-sized copies
        # or normalizations are needed during a training update.
        rows = bank_h.detach().float().masked_fill(~common[None, :, None, None], 0)
        if not rows.isfinite().all():
            raise ValueError("Non-finite features in shared training references")
        rows = _center_unit(rows).transpose(1, 2).contiguous()
        contrast = None
        # A K by K product is cheaper than two K by D products only for K <= 2D.
        if k <= 2 * d and s * r * k * k * rows.element_size() <= max_gram_bytes:
            with torch.autocast(device_type=rows.device.type, enabled=False):
                contrast = rows @ rows.transpose(-1, -2)
                if s > 1:
                    contrast.sub_(contrast.mean(dim=0, keepdim=True)).mul_(s / (s - 1))
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("contrast", contrast, persistent=False)
        self.register_buffer("common", common, persistent=False)
        self.register_buffer("columns", torch.arange(k, device=rows.device), persistent=False)

    def forward(self, query, subject_ids, excluded=None):
        """Match [B,R,D] queries. For unseen objects use excluded=None or -1."""
        s, r, k, d = self.rows.shape
        if (
            not isinstance(query, torch.Tensor)
            or query.ndim != 3
            or query.shape[1:] != (r, d)
            or query.size(0) == 0
            or not query.is_floating_point()
            or query.device != self.rows.device
        ):
            raise ValueError("Expected nonempty floating ROI queries [B,R,D] on the Bank device")
        b = query.size(0)
        for ids in (subject_ids,) if excluded is None else (subject_ids, excluded):
            if (
                not isinstance(ids, torch.Tensor)
                or ids.dtype != torch.long
                or ids.shape != (b,)
                or ids.device != query.device
            ):
                raise ValueError(
                    "Subject and reference indices must be long [B] on the query device"
                )
        invalid = (subject_ids < 0) | (subject_ids >= s)
        allowed = self.common.expand(b, k)
        if excluded is not None:
            invalid = invalid | (excluded < -1) | (excluded >= k)
            allowed = allowed & (excluded[:, None] != self.columns)
        if invalid.any():
            raise ValueError("Subject or excluded reference index outside Bank bounds")
        allowed = allowed[:, None, :]
        batch = torch.arange(b, device=query.device)
        with torch.autocast(device_type=query.device.type, enabled=False):
            # [S,R,B,K]. Broadcast the small query batch, never the Bank.
            q = _center_unit(query.float()).transpose(0, 1)
            logits = q @ self.rows.transpose(-1, -2)
            scores = logits.permute(2, 0, 1, 3)[batch, subject_ids]
            weights = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
            w = weights.transpose(0, 1)
            if self.contrast is not None:
                profiles = w @ self.contrast
                result = profiles.permute(2, 0, 1, 3)[batch, subject_ids]
            else:
                # Associative equivalent avoids quadratic storage for large K.
                profiles = (w @ self.rows) @ self.rows.transpose(-1, -2)
                own = profiles.permute(2, 0, 1, 3)[batch, subject_ids]
                if s > 1:
                    own = own - (profiles.sum(0).transpose(0, 1) - own) / (s - 1)
                result = own
            return result.masked_fill(~allowed, 0)
