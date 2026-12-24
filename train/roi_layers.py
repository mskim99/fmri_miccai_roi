"""ROI-specific masked attention for the frozen fMRI ViT."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from train.roi_masks import ROI_NAMES, SIDE


@torch.no_grad()
def encode_roi_frames(
    fmri, subj, encoders, roi_masks, *, groups=None, return_cls=False, return_patches=False
):
    """Select before attention, keeping each selected patch's original position."""
    if return_patches and not return_cls:
        raise ValueError("G33 patch extraction needs ROI CLS")
    if return_cls and groups is not None:
        raise ValueError("ROI CLS and functional groups are separate G33 modes")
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
    if return_cls:
        cls_frames = torch.empty_like(result)
    if return_patches:
        # Pack in (ROI, original 16x16 patch index) order, including overlapping ROIs.
        length = int((roi_masks > 0).sum(dim=(1, 2)).max())
        packed = result.new_zeros(b, length, d)
    # Preserve the original pooling arithmetic for every mode. Optional local
    # descriptors are independent outputs of the very same frozen ViT pass.
    if groups is not None:
        details = result.new_zeros(b, len(ROI_NAMES), groups.size(-2), d)
    for si in subj.unique().tolist():
        rows = torch.where(subj == si)[0]
        enc = encoders[si]
        patches = enc.patch_embed(fmri[rows].reshape(-1, 1, SIDE, SIDE))
        patches = patches + enc.pos_embed[:, 1:]
        cls = (enc.cls_token + enc.pos_embed[:, :1]).expand(len(patches), -1, -1)
        pooled = []
        offset = 0
        for roi, mask in enumerate(roi_masks[si]):
            # Each ROI gets a separate attention sequence, without padding.
            ids = torch.where(mask > 0)[0]
            x = torch.cat((cls, patches.index_select(1, ids)), 1)
            for block in enc.blocks:
                x = block(x)
            sequence = enc.norm(x)
            if return_cls:
                # One CLS for each ROI attention sequence, from the very same ViT pass.
                cls_frames[rows, :, roi] = sequence[:, 0].float().reshape(len(rows), t, d)
            x = sequence[:, 1:].float()
            if return_patches:
                # Average time only. Preserve the unweighted ViT output before ROI pooling.
                end = offset + len(ids)
                packed[rows, offset:end] = x.reshape(len(rows), t, len(ids), d).mean(1)
                offset = end
            w = mask[ids] / mask[ids].sum()
            pooled.append((x * w[None, :, None]).sum(1))
            if groups is not None:
                # Pool before the ROI-level LayerNorm and keep the subtraction
                # in FP32 even when the transformer uses mixed precision.
                with torch.autocast(device_type=x.device.type, enabled=False):
                    g = groups[si, roi].index_select(1, ids)
                    mass = g.sum(-1, keepdim=True)
                    local = (g / mass.masked_fill(mass == 0, 1)) @ x
                    delta = (local - pooled[-1][:, None]).masked_fill(mass == 0, 0)
                    details[rows, roi] = delta.view(len(rows), t, len(g), d).mean(1)
        result[rows] = torch.stack(pooled, 1).view(len(rows), t, len(pooled), d)
    result = F.layer_norm(result, (d,))
    if return_cls:
        cls_rows = F.layer_norm(cls_frames, (d,))
        return (result, cls_rows, packed) if return_patches else (result, cls_rows)
    return result if groups is None else (result, details)
