"""Shared ROI operators. The two models define their own graphs and freeze policies."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from train.model import AppHead, BranchDecoderLayer
from train.roi_masks import ROI_NAMES, P, SIDE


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
    # Same non-background input standardization as the v4 encoder.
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


class ROILayers(nn.Module):
    """Common ViT routing, buffers, branch layers and decoder operations."""

    arch = "roi_v1"
    match_in = "roi"

    def __init__(
        self,
        encoder,
        n_classes,
        n_subjects,
        bank,
        roi_masks,
        bank_c=32,
        bank_lam=0.9,
        n_query=1374,
        decoder_dim=768,
    ):
        super().__init__()
        if len(encoder) != n_subjects or not n_subjects:
            raise ValueError("Supply one frozen encoder entry per subject")
        if bank < 2 or bank_c < 3 or not 0 <= bank_lam <= 1:
            raise ValueError("Use >=2 references, bank_c >=3, and 0 <= bank_lam <= 1")
        if decoder_dim <= 0 or decoder_dim % 12 or n_query <= 0:
            raise ValueError("Use positive query count and a decoder width divisible by 12")
        masks = torch.as_tensor(roi_masks, dtype=torch.float32).detach().clone()
        r = len(ROI_NAMES)
        if (
            masks.shape != (n_subjects, r, P)
            or not torch.isfinite(masks).all()
            or (masks < 0).any()
            or (masks.sum(-1) <= 0).any()
            or (masks.sum(1) > 1.00001).any()
        ):
            raise ValueError("Expected normalized, nonempty ROI masks [S,6,256]")
        self.register_buffer("roi_masks", masks)
        self.encoders = nn.ModuleList(e.requires_grad_(False).eval() for e in encoder)
        d = encoder[0].pos_embed.shape[-1]
        if any(
            e.pos_embed.shape[1:] != (P + 1, d) or e.patch_embed.num_patches != P for e in encoder
        ):
            raise ValueError("ROI mode needs compatible 256-patch fMRI encoders")
        self.bank_lam = bank_lam
        self.register_buffer("bank_h", torch.zeros(n_subjects, bank, r, bank_c))
        self.register_buffer("bank_ok", torch.zeros(n_subjects, bank, dtype=torch.bool))
        self.register_buffer("prototypes", torch.zeros(n_classes, 1024))

    def init_branches(self, bank, dc, bri_head):
        """Both branches take the same [batch, ROI, reference] input."""
        r = len(ROI_NAMES)
        h = dc // 2
        self.roi_embed = nn.Parameter(torch.randn(1, r, h) * 0.02)
        self.sem_in = nn.Sequential(nn.Linear(bank, h), nn.GELU(), nn.LayerNorm(h))
        self.sem_pool = nn.Linear(h, 1)
        self.sem_clip_proj = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, 1024))
        self.sem_tok = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, dc))
        self.app_in = nn.Sequential(nn.Linear(bank, h), nn.GELU(), nn.LayerNorm(h))
        self.app = AppHead(d=h, n_tok=r, h=min(256, h))
        self.app_tok = nn.Sequential(nn.LayerNorm(r * h), nn.Linear(r * h, dc))
        if bri_head:
            self.bri = nn.Linear(dc, 1)

    def init_decoder(self, n_query, dc):
        self.type_emb = nn.Parameter(torch.randn(1, 2, dc) * 0.02)
        self.query = nn.Parameter(torch.randn(1, n_query, dc) * 0.02)
        self.dec = nn.ModuleList(BranchDecoderLayer(dc, 12, 4 * dc) for _ in range(2))
        self.tok_out = nn.Sequential(nn.LayerNorm(dc), nn.Linear(dc, 1024))

    def train(self, mode=True):
        super().train(mode)
        self.encoders.eval()
        return self

    def trainable_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoders.")}

    def encode_frames(self, fmri, subj):
        return encode_roi_frames(fmri, subj, self.encoders, self.roi_masks)

    @staticmethod
    def subject_ids(fmri, subj, perceptive_override):
        if perceptive_override not in (None, "keep"):
            raise ValueError("ROI mode has no legacy perceptive override. Select keep.")
        if subj is None:
            subj = torch.zeros(len(fmri), dtype=torch.long, device=fmri.device)
        return subj

    @staticmethod
    def normalize_profiles(profiles):
        # Scale per ROI without reactivating excluded coordinates.
        scale = profiles.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        return profiles / scale

    def semantic_branch(self, p):
        sem = self.sem_in(p) + self.roi_embed
        attn = self.sem_pool(sem).squeeze(-1).float().softmax(-1)
        visual = self.sem_clip_proj((attn[..., None] * sem).sum(1))
        sem_vec = self.sem_tok(visual)
        return sem_vec, visual, attn

    def appearance_branch(self, p):
        app = self.app_in(p) + self.roi_embed
        app_vec = self.app_tok(app.flatten(1))
        return app_vec, app

    def decode(self, semantic, appearance):
        sem_vec, visual, attn = semantic
        app_vec, app = appearance
        memory = torch.stack((sem_vec, app_vec), 1) + self.type_emb
        x = self.query.expand(len(sem_vec), -1, -1)
        for layer in self.dec:
            x = layer(x, memory)
        out = {
            "sem_attn": attn,
            "sem_clip": F.normalize(visual.float(), dim=-1),
            "sem_vec": sem_vec,
            "app_vec": app_vec,
            "app": self.app(app),
            "cond_tokens": self.tok_out(x),
        }
        if hasattr(self, "bri"):
            out["bri"] = self.bri(app_vec).squeeze(-1)
        return out
