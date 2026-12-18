"""Independent ROI reference matching and peer contrast for fMRI-Prism.

Bank columns always refer to the same ordered training UIDs across subjects.
Only the intersection of observed UIDs enters the contrast. Missing columns
remain in the output, with value zero, so downstream projections stay aligned.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def _check(query, bank_h, bank_ok, subj, bank_idx):
    if bank_h.ndim != 4 or query.ndim != 3:
        raise ValueError("Expected bank_h [S,K,R,D] and query [B,R,D]")
    S, K, R, D = bank_h.shape
    B = query.shape[0]
    if not min(S, K, R, B) or D < 2 or query.shape[1:] != (R, D):
        raise ValueError("ROI query and bank dimensions must agree, with D >= 2")
    if bank_ok.shape != (S, K) or bank_ok.dtype != torch.bool:
        raise ValueError("Expected a boolean bank_ok of shape [S,K]")
    if subj.shape != (B,) or subj.dtype != torch.long or ((subj < 0) | (subj >= S)).any():
        raise ValueError("Expected one valid subject index per query")
    if bank_idx is not None and (
        bank_idx.shape != (B,)
        or bank_idx.dtype != torch.long
        or ((bank_idx < -1) | (bank_idx >= K)).any()
    ):
        raise ValueError("Expected one reference index per query (-1 for an unseen UID)")


def _center_unit(x):
    # Constant features have no preferred match. Map to zero to avoid NaNs.
    return F.normalize(x - x.mean(-1, keepdim=True), dim=-1, eps=1e-6)


def roi_match(query, bank_h, bank_ok, subj, bank_idx=None):
    """Return a [B,R,K] profile and diagnostics without modifying the bank.

    query is [B,R,D], bank_h [S,K,R,D], bank_ok [S,K], subj [B]. bank_idx
    names the excluded training UID per example. Supply -1 or None for unseen
    UIDs. A single subject uses its own similarity without peer subtraction.
    """
    _check(query, bank_h, bank_ok, subj, bank_idx)
    S, K = bank_ok.shape
    B, R = query.shape[:2]
    common = bank_ok.all(0)
    if common.sum() < 2:
        raise ValueError(
            "ROI matching needs at least two shared training UIDs. "
            "Check subject coverage, reference order and bank initialization."
        )
    allowed = common.expand(B, K)
    if bank_idx is not None:
        allowed = allowed & (bank_idx[:, None] != torch.arange(K, device=query.device))
    allowed = allowed[:, None, :]  # broadcast over ROIs
    with torch.autocast(device_type=query.device.type, enabled=False):
        # A separate normalized tensor lets the caller update the EMA before
        # backward without invalidating any saved tensors in the gradient graph.
        U = _center_unit(bank_h.detach().float().masked_fill(~common[None, :, None, None], 0))
        rows = torch.arange(B, device=query.device)
        scores = torch.einsum("brd,skrd->bsrk", _center_unit(query.float()), U)[rows, subj]
        w = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)

        # Evaluate (w^T U) U^T for each subject. No [K,K] matrix is built.
        matched = torch.einsum("brk,skrd->bsrd", w, U)
        response = torch.einsum("bsrd,skrd->bsrk", matched, U)
        own = response[rows, subj]
        profile = own - (response.sum(1) - own) / (S - 1) if S > 1 else own
        # Exclude the matching reference from both axes of the similarity matrix.
        profile = profile.masked_fill(~allowed, 0)

        entropy = -(w * w.clamp_min(1e-30).log()).sum(-1).mean(-1)
        peak = w.amax(-1).mean(-1)
        stats = {
            "bank_w_ent": entropy.mean(),
            "bank_w_max": peak.mean(),
            "bank_w_ent_b": entropy,
            "bank_w_max_b": peak,
            "bank_r_mean": scores.detach().masked_fill(~allowed, 0).sum() / (allowed.sum() * R),
            "bank_tau": scores.new_tensor(1.0),
            "roi_weights": w,
        }
    return profile, stats


@torch.no_grad()
def update_roi_bank(bank_h, bank_ok, query, subj, bank_idx, momentum):
    """Update raw features after matching. The caller controls training mode.

    Repeated observations of the same (subject, UID) in one batch contribute
    their arithmetic mean to a single EMA update. Unseen UIDs never get added.
    """
    if bank_idx is None:
        return
    _check(query, bank_h, bank_ok, subj, bank_idx)
    if not 0 <= momentum <= 1:
        raise ValueError("Bank momentum must lie in [0,1]")
    keep = bank_idx >= 0
    if not keep.any():
        return
    K = bank_h.shape[1]
    ids, inverse, count = torch.unique(
        subj[keep] * K + bank_idx[keep], return_inverse=True, return_counts=True
    )
    key = (ids // K, ids % K)
    sums = query.new_zeros((len(ids), *query.shape[1:]), dtype=torch.float32)
    new = sums.index_add_(0, inverse, query[keep].float()) / count[:, None, None]
    prev = bank_h[key].float()
    updated = torch.where(bank_ok[key][:, None, None], momentum * prev + (1 - momentum) * new, new)
    bank_h[key] = updated.to(bank_h.dtype)
    bank_ok[key] = True
