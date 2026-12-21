"""ROI-specific masked attention for the frozen fMRI ViT."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from train.roi_masks import ROI_NAMES, SIDE


@torch.no_grad()
def encode_roi_frames(fmri, subj, encoders, roi_masks):
    """Select before attention, keeping each selected patch's original position."""
    if fmri.ndim != 4 or fmri.shape[2:] != (SIDE, SIDE):
        raise ValueError("Expected fMRI [B,T,256,256]")
    b, t = fmri.shape[:2]
    if (
        subj.shape != (b,)
        or subj.dtype != torch.long
        or ((subj < 0) | (subj >= len(encoders))).any()
    ):
        raise ValueError("Invalid fMRI subject indices")
    # Standardize each frame over foreground pixels only.
    m = (fmri != 0).to(fmri.dtype)
    n = m.sum((2, 3), keepdim=True).clamp_min(1)
    mu = (fmri * m).sum((2, 3), keepdim=True) / n
    sd = (((fmri - mu).square() * m).sum((2, 3), keepdim=True) / n).sqrt()
    fmri = (fmri - mu) * m / (sd + 1e-6)
    d = encoders[0].pos_embed.size(-1)
    result = fmri.new_empty(b, t, len(ROI_NAMES), d, dtype=torch.float32)
    for si in subj.unique().tolist():
        rows = torch.where(subj == si)[0]
        enc = encoders[si]
        patches = enc.patch_embed(fmri[rows].reshape(-1, 1, SIDE, SIDE))
        patches = patches + enc.pos_embed[:, 1:]
        cls = (enc.cls_token + enc.pos_embed[:, :1]).expand(len(patches), -1, -1)
        pooled = []
        for mask in roi_masks[si]:
            # Each ROI gets a separate attention sequence, without padding.
            ids = torch.where(mask > 0)[0]
            x = torch.cat((cls, patches.index_select(1, ids)), 1)
            for block in enc.blocks:
                x = block(x)
            x = enc.norm(x)[:, 1:].float()
            w = mask[ids] / mask[ids].sum()
            pooled.append((x * w[None, :, None]).sum(1))
        result[rows] = torch.stack(pooled, 1).view(len(rows), t, len(pooled), d)
    return F.layer_norm(result, (d,))
