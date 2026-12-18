"""fMRI-Prism layers, frozen ViT encoders and model checkpoint loading.

Training and inference share the encoder loader. Run this file with
--check-encoder PATH to test a checkpoint on CPU without loading a dataset.
"""

from __future__ import annotations

# Also support running this file directly from a checkout.
if __name__ == "__main__" and not __package__:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from zipfile import is_zipfile

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class EncoderConfig:
    """Default MinD-3D++ ViT parameters, matching the original mind3d_pp.yaml."""

    patch_size: int = 16
    image_size: tuple[int, int] = (256, 256)
    embed_dim: int = 1024
    num_heads: int = 16
    drop_rate: float = 0.01
    in_chans: int = 1
    encoder_depth: int = 24


def encoder_config(repo=None):
    """Read the shared root YAML or an explicitly selected external encoder."""
    from omegaconf import OmegaConf

    source = Path(repo).expanduser() if repo is not None else ROOT
    if source.is_dir():
        source = source / "mind3d_pp.yaml"
    if not source.is_file():
        raise FileNotFoundError(f"Missing encoder YAML: {source}")
    return OmegaConf.load(source).model.params.fmri_encoder_config


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda")


# region V4 sparse structure and A11 text SLat adapters


class LoRALinear(nn.Module):
    """Train the full query projection or only the value rows of a fused [K, V]."""

    def __init__(self, base, rank, alpha, part="q"):
        super().__init__()
        if part not in ("q", "v") or (part == "v" and base.out_features % 2):
            raise ValueError("Expected a query projection or an even-sized fused KV projection")
        if rank < 1 or not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("LoRA rank and alpha must be positive")
        self.base = base.requires_grad_(False)
        self.part = part
        self.scale = alpha / rank
        rows = base.out_features // 2 if part == "v" else base.out_features
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(rows, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    def forward(self, x):
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        if self.part == "v":
            key, value = out.chunk(2, dim=-1)
            return torch.cat((key, value + delta.to(value.dtype)), dim=-1)
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def merged(self):
        """Return a replacement matrix, leaving the model and any bias unchanged."""
        weight = self.base.weight.float().clone()
        weight[-self.lora_B.size(0) :].addmm_(
            self.lora_B.float(), self.lora_A.float(), alpha=self.scale
        )
        return weight


def inject_lora(flow, rank, alpha):
    """Freeze the flow and return only the newly installed trainable parameters."""
    if not len(flow.blocks):
        raise ValueError("The flow has no cross-attention blocks")
    flow.requires_grad_(False)
    for block in flow.blocks:
        attn = block.cross_attn
        attn.to_q = LoRALinear(attn.to_q, rank, alpha, "q")
        attn.to_kv = LoRALinear(attn.to_kv, rank, alpha, "v")
    return {name: p for name, p in flow.named_parameters() if p.requires_grad}


def merged_lora_weights(flow):
    """Export the exact Q/KV keys expected by the inference-time flow loaders."""
    return {
        f"blocks.{i}.cross_attn.{name}.weight": getattr(block.cross_attn, name).merged().cpu()
        for i, block in enumerate(flow.blocks)
        for name in ("to_q", "to_kv")
    }


# endregion


# region Frame encoder


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """Encode horizontal positions first, matching the original patch ordering."""
    if embed_dim % 4:
        raise ValueError("The embedding dimension must be divisible by four.")
    height, width = grid_size
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    n = embed_dim // 4
    omega = 1.0 / (10000 ** (np.arange(n, dtype=np.float64) / n))

    def encode(axis):
        angles = np.einsum("m,d->md", axis.reshape(-1), omega)
        return np.concatenate([np.sin(angles), np.cos(angles)], axis=1)

    positions = np.concatenate([encode(grid_x), encode(grid_y)], axis=1)
    if cls_token:
        positions = np.concatenate([np.zeros((1, embed_dim)), positions], axis=0)
    return positions


class PatchEmbed2D(nn.Module):
    """Project non-overlapping patches of an fMRI frame into a token sequence."""

    def __init__(self, img_size, patch_size, in_chans, embed_dim):
        super().__init__()
        self.img_size = img_size
        if any(size % patch_size for size in img_size):
            raise ValueError("Each image dimension must be divisible by the patch size.")
        self.num_h, self.num_w = (size // patch_size for size in img_size)
        self.num_patches = self.num_h * self.num_w
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        if x.shape[-2:] != self.img_size:
            raise ValueError(f"Expected frames of size {self.img_size}, got {tuple(x.shape[-2:])}.")
        return self.proj(x).flatten(2).transpose(1, 2).contiguous()


class fMRI_Encoder(nn.Module):
    """Return the normalized CLS and patch tokens of each input frame."""

    def __init__(self, config):
        super().__init__()
        from timm.models.vision_transformer import Block as TransBlock

        dim = config.embed_dim
        drop = config.drop_rate
        self.patch_embed = PatchEmbed2D(
            tuple(config.image_size), config.patch_size, config.in_chans, dim
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.patch_embed.num_patches + 1, dim), requires_grad=False
        )
        self.blocks = nn.ModuleList(
            TransBlock(
                dim,
                config.num_heads,
                mlp_ratio=4.0,
                qkv_bias=True,
                proj_drop=drop,
                attn_drop=drop,
                drop_path=drop,
                norm_layer=nn.LayerNorm,
            )
            for _ in range(config.encoder_depth)
        )
        self.norm = nn.LayerNorm(dim)

        # Preserve the original checkpoint keys and seeded initialization order.
        self.clip_norm = nn.LayerNorm(dim)
        self.initialize_weights()
        self.aggregation = nn.Linear(64 * 6, 4)

    @torch.no_grad()
    def initialize_weights(self):
        grid = (self.patch_embed.num_h, self.patch_embed.num_w)
        pos = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], grid, cls_token=True)
        self.pos_embed.copy_(torch.from_numpy(pos).float().unsqueeze(0))
        weight = self.patch_embed.proj.weight
        nn.init.xavier_uniform_(weight.view(weight.shape[0], -1))
        nn.init.normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def forward_encoder_wo_pred(self, x):
        x = self.patch_embed(x) + self.pos_embed[:, 1:, :]
        cls = self.cls_token + self.pos_embed[:, :1, :]
        x = torch.cat((cls.expand(x.shape[0], -1, -1), x), dim=1)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, x):
        return self.forward_encoder_wo_pred(x)


# endregion


# region Branches, reference bank and decoder


class ResMLP(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n = nn.LayerNorm(d)
        self.f1 = nn.Linear(d, h)
        self.f2 = nn.Linear(h, d)

    def forward(self, x):
        return x + self.f2(F.gelu(self.f1(self.n(x))))


class ResFFN(nn.Module):
    """Residual block with a zero-initialized output projection."""

    def __init__(self, d=1024, h=2048):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, h)
        self.fc2 = nn.Linear(h, d)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.ln(x))))


class AppHead(nn.Module):
    """Predict two texture components from time-averaged appearance tokens."""

    def __init__(self, d=1024, r=8, n_tok=257, h=256):
        super().__init__()
        self.n = nn.LayerNorm(d)
        self.red = nn.Linear(d, r)
        self.lin = nn.Linear(n_tok * r, 2)
        self.mlp = nn.Sequential(
            nn.Linear(d, h),
            nn.GELU(),
            nn.Linear(h, h),
            nn.GELU(),
            nn.Linear(h, h),
            nn.GELU(),
            nn.LayerNorm(h),
            nn.Linear(h, 2),
        )
        for m in (self.lin, self.mlp[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.n(x)
        return self.lin(self.red(x).flatten(1)) + self.mlp(x.mean(1))


class BranchDecoderLayer(nn.Module):
    """Self-attention, semantic cross-attention and a feed-forward network."""

    def __init__(self, d, nh, ff, dropout=0.0):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, nh, dropout=dropout, batch_first=True)
        self.ca_s = nn.MultiheadAttention(d, nh, dropout=dropout, batch_first=True)

        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.n3 = nn.LayerNorm(d)
        self.f1 = nn.Linear(d, ff)
        self.f2 = nn.Linear(ff, d)
        self.do = nn.Dropout(dropout)

    def forward(self, x, ms):
        h = self.n1(x)
        x = x + self.do(self.sa(h, h, h, need_weights=False)[0])

        h = self.n2(x)
        x = x + self.do(self.ca_s(h, ms, ms, need_weights=False)[0])

        return x + self.do(self.f2(self.do(F.gelu(self.f1(self.n3(x))))))


class TemporalStem(nn.Module):
    """Apply a temporal depthwise convolution independently to each patch."""

    def __init__(self, d, k=3):
        super().__init__()
        self.n = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.out = nn.Linear(d, d)

    def forward(self, x, femb):
        B, T, N, D = x.shape
        h = (self.n(x) + femb[:, :, None, :]).permute(0, 2, 3, 1).reshape(B * N, D, T)
        h = F.gelu(self.conv(h)).reshape(B, N, D, T).permute(0, 3, 1, 2)
        return self.out(h)


def _route(mods, idx, x):
    """Apply subject-specific modules, then restore the original batch order."""

    if len(mods) == 1:
        return mods[0](x)
    outs, order = [], []
    for s in idx.unique().tolist():
        m = (idx == s).nonzero(as_tuple=True)[0]
        order.append(m)
        outs.append(mods[s](x[m]))
    order = torch.cat(order)
    inv = torch.empty_like(order)
    inv[order] = torch.arange(len(order), device=order.device)

    return torch.cat(outs)[inv]


class Prism(nn.Module):
    """Shared temporal encoder and decoder with subject-specific readouts."""

    def __init__(
        self,
        encoder,
        n_classes,
        n_subjects,
        bank,
        bank_c=32,
        bank_lam=0.9,
        match_in="bank",
        bank_temp=False,
        bri_head=False,
        film=True,
        dropout=0.0,
        n_query=1374,
        in_norm=True,
        feat_norm=True,
        vit_lin=32,
    ):
        super().__init__()
        d, dc = 1024, 768
        self.splits = (384, 384, 256)
        ds, dv, dp = self.splits
        K = n_subjects
        if bank < 2 or match_in not in ("bank", "sem"):
            raise ValueError("Use at least two bank references and 'bank' or 'sem' matching.")
        self.in_norm, self.feat_norm = in_norm, feat_norm
        self.drop = nn.Dropout(dropout)
        self.use_film = film
        self.finetuning = False
        encs = list(encoder) if isinstance(encoder, (list, tuple, nn.ModuleList)) else [encoder]
        if len(encs) != K:
            raise ValueError("Each subject needs an encoder entry.")
        self.encoders = nn.ModuleList(e.requires_grad_(False).eval() for e in encs)

        if feat_norm:
            self.register_buffer("feat_mu", torch.zeros(K, 257, d))
            self.register_buffer("feat_sd", torch.ones(K, 257, d))

        if bri_head:
            self.bri = nn.Linear(dc, 1)
        self.app = nn.ModuleList(AppHead(dv) for _ in range(K))
        self.frame_emb = nn.Embedding(10, d)
        self.temporal = TemporalStem(d)

        self.shared = nn.Sequential(
            ResMLP(d, 2 * d), nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d)
        )

        self.sem_pool = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(ds), nn.Linear(ds, 1)) for _ in range(K)
        )

        self.sem_clip_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(ds), nn.Linear(ds, 1024), nn.GELU(), nn.Linear(1024, 1024)
                )
                for _ in range(K)
            ]
        )
        self.sem_tok = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, dc)) for _ in range(K)]
        )

        self.sem_blk = nn.ModuleList(nn.Sequential(ResFFN(), ResFFN()) for _ in range(K))
        if vit_lin:
            self.sem_vred = nn.ModuleList([nn.Linear(d, vit_lin) for _ in range(K)])
            self.sem_vlin = nn.ModuleList([nn.Linear(256 * vit_lin, 1024) for _ in range(K)])
            for m in self.sem_vlin:
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        self.register_buffer("prototypes", torch.zeros(n_classes, 1024))

        # Reserve the original optimizer slot and consume the same seed sequence
        # as the old projector before initializing bank_lin and its replacement.
        self.subj_proj = nn.Linear(dp, 256)
        self.bank_lam, self.bank_c = bank_lam, bank_c
        self.bank_lin = nn.Linear(dp, bank_c)
        self.bank_bn = nn.BatchNorm1d(bank_c)
        self.register_buffer("bank_h", torch.zeros(K, bank, 256 * bank_c))
        self.register_buffer("bank_ok", torch.zeros(K, bank, dtype=torch.bool))
        self.subj_proj = nn.Sequential(nn.Linear(bank, 256), nn.BatchNorm1d(256), nn.GELU())
        self.match_in = match_in
        if match_in == "sem":
            self.match_lin = nn.Linear(dc, 256)
            self.match_bn = nn.BatchNorm1d(256)
            self.register_buffer("sm_mu", torch.zeros(K, dc))
            self.register_buffer("sm_sd", torch.ones(K, dc))
            self.register_buffer("match_h", torch.zeros(K, bank, 256))
            self.register_buffer("match_ok", torch.zeros(K, bank, dtype=torch.bool))
        if bank_temp:
            self.bank_t = nn.Parameter(torch.tensor(-2.659260036932778))

        self.subj_cls = nn.Linear(256, max(n_subjects, 1))
        self.film = nn.Linear(256, 2 * dc)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        # Kept for state and optimizer compatibility with legacy checkpoints.
        self.time_emb = nn.Embedding(10, dc)

        self.query = nn.Parameter(torch.randn(1, n_query, dc) * 0.02)

        self.type_emb = nn.Parameter(torch.zeros(4, dc))
        self.dec = nn.ModuleList(BranchDecoderLayer(dc, 12, 4 * dc, dropout) for _ in range(2))

        self.tok_out = nn.Sequential(nn.LayerNorm(dc), nn.Linear(dc, 1024))

    def train(self, mode=True):
        super().train(mode)
        self.encoders.eval()
        # The original fine-tuning loop updates the bank with fixed BN statistics.
        if self.finetuning:
            for child in self.children():
                child.eval()
        return self

    def bank_cur(self, p):
        """Project patches, average over frames and flatten per object."""

        with torch.autocast("cuda", enabled=False):
            B, T = p.shape[:2]
            x = self.bank_lin(p[:, :, 1:].float())
            x = self.bank_bn(x.flatten(0, 2)).view(B, T, -1, self.bank_c).mean(1)
            return x.flatten(1)

    def match_cur(self, s, subj):
        """Project a detached semantic feature for reference matching."""

        with torch.autocast("cuda", enabled=False):
            return self.match_bn(self.match_lin((s.float() - self.sm_mu[subj]) / self.sm_sd[subj]))

    @torch.no_grad()
    def _accumulate(self, table, valid, current, subjects, indices, own):
        key = (subjects[own], indices[own])
        new = current[own].float()
        table[key] = torch.where(
            valid[key][:, None], self.bank_lam * table[key] + (1 - self.bank_lam) * new, new
        )
        valid[key] = True

    def _bank(self, p, subj, bank_idx, sm=None):
        """Match reference objects, then contrast subject similarity profiles."""

        def cn(x):
            return F.normalize(x - x.mean(-1, keepdim=True), dim=-1)

        hc = self.bank_cur(p)
        with torch.autocast("cuda", enabled=False):
            U = cn(self.bank_h.float())
            S, K, _ = U.shape
            B = len(hc)
            rows = torch.arange(B, device=hc.device)
            if sm is None:
                features, references = hc, U
            else:
                features = self.match_cur(sm, subj)
                references = cn(self.match_h.float())
            r = (cn(features) @ references.reshape(S * K, -1).t()).view(B, S, K)[rows, subj]
            # Scale before masking to avoid gradients through -inf / tau.
            tau = self.bank_t.exp().clamp(0.01, 1.0) if hasattr(self, "bank_t") else r.new_ones(())
            lg = r / tau

            own = None
            if bank_idx is not None:
                own = (bank_idx >= 0) & (bank_idx < K)
                if own.any():
                    lg = lg.masked_fill(
                        F.one_hot(bank_idx.clamp(0, K - 1), K).bool() & own[:, None],
                        float("-inf"),
                    )
            w = torch.softmax(lg, -1)

            # Compute w^T U U^T without materializing the K by K matrices.
            A = torch.einsum("bk,skd->bsd", w, U)
            Sv = torch.einsum("bsd,skd->bsk", A, U)
            mine = Sv[rows, subj]
            pv = mine - (Sv.sum(1) - mine) / (S - 1) if S > 1 else mine
            ent = -(w * torch.log(w.clamp_min(1e-30))).sum(-1)
            peak = w.max(-1).values
            info = {
                "bank_w_ent": ent.mean(),
                "bank_w_max": peak.mean(),
                "bank_r_mean": r.mean().detach(),
                "bank_w_ent_b": ent,
                "bank_w_max_b": peak,
                "bank_tau": tau.detach(),
            }
        if self.training and own is not None and own.any():
            self._accumulate(self.bank_h, self.bank_ok, hc, subj, bank_idx, own)
            if sm is not None:
                self._accumulate(self.match_h, self.match_ok, features, subj, bank_idx, own)
        return pv, info

    def trainable_state_dict(self):
        """Save readouts, buffers and the decoder without duplicating frozen ViTs."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoders.")}

    def _vit(self, e, x):
        B, T = x.shape[:2]
        return e.forward_encoder_wo_pred(x.reshape(B * T, 1, 256, 256)).view(B, T, 257, -1)

    @torch.no_grad()
    def encode_frames(self, fmri, subj):
        """Map [B, T, 256, 256] to [B, T, 257, 1024]."""

        if self.in_norm:
            m = (fmri != 0).to(fmri.dtype)
            n = m.sum((2, 3), keepdim=True).clamp_min(1)
            mu = (fmri * m).sum((2, 3), keepdim=True) / n
            sd = (((fmri - mu) ** 2 * m).sum((2, 3), keepdim=True) / n).sqrt() + 1e-6
            fmri = (fmri - mu) / sd * m

        if len(self.encoders) == 1:
            return self._vit(self.encoders[0], fmri)

        outs, order = [], []
        for s in subj.unique().tolist():
            m = (subj == s).nonzero(as_tuple=True)[0]
            order.append(m)
            outs.append(self._vit(self.encoders[s], fmri[m]))
        order = torch.cat(order)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(len(order), device=order.device)
        return torch.cat(outs)[inv]

    def forward(
        self,
        fmri,
        frame_idx,
        subj=None,
        perceptive_override=None,
        bank_idx=None,
        bank_init=False,
    ):

        if subj is None:
            subj = torch.zeros(fmri.shape[0], dtype=torch.long, device=fmri.device)
        tok = self.encode_frames(fmri, subj).float()
        if self.feat_norm:
            tok = (tok - self.feat_mu[subj][:, None]) / self.feat_sd[subj][:, None]

        x = self.temporal(tok, self.frame_emb(frame_idx))
        mixed = self.drop(self.shared(x))
        s, v, p = mixed.split(self.splits, dim=-1)
        if bank_init and self.match_in == "bank":
            return {"bank_cur": self.bank_cur(p)}

        if not bank_init:
            appearance = _route(self.app, subj, v.mean(1))
        st = s[:, :, 1:].mean(1)
        sl = _route(self.sem_pool, subj, st).squeeze(-1).float()
        aw = torch.softmax(sl, -1)
        sv = _route(self.sem_clip_proj, subj, (aw[..., None].to(st.dtype) * st).sum(1))

        if hasattr(self, "sem_vlin"):
            sv = sv + _route(
                self.sem_vlin,
                subj,
                _route(self.sem_vred, subj, tok[:, :, 1:].mean(1)).flatten(1),
            )

        sem_clip = F.normalize(sv, dim=-1)
        sem_feat = _route(self.sem_tok, subj, _route(self.sem_blk, subj, sv))[:, None]
        sem_vec = sem_feat[:, 0]
        sm = sem_vec.detach().float() if self.match_in == "sem" else None
        if bank_init:
            return {
                "bank_cur": self.bank_cur(p),
                "sv_raw": sm,
                "match_cur": self.match_cur(sm, subj),
            }

        out = {
            "sem_attn": aw,
            "sem_clip": sem_clip,
            "sem_vec": sem_vec,
            "sem_feat": sem_feat,
            "var_vec": v[:, :, 1:].mean((1, 2)),
            "app": appearance,
        }
        if hasattr(self, "bri"):
            out["bri"] = self.bri(sem_vec.float()).squeeze(-1)
        pv = p.mean((1, 2))
        pb, info = self._bank(p, subj, bank_idx, sm)
        out.update(info)
        if perceptive_override == "mean":
            pv = pv.mean(0, keepdim=True).expand_as(pv)
            pb = pb.mean(0, keepdim=True).expand_as(pb)
        with torch.autocast("cuda", enabled=False):
            h = self.subj_proj(pb.float())
        out.update(z_B=h, bank_p=pb, subj_logit=self.subj_cls(h), perc_vec=pv)
        ms = self.drop(out["sem_feat"] + self.type_emb[0])
        if self.use_film:
            gamma, beta = self.film(h).chunk(2, -1)
            ms = ms * (1 + gamma[:, None]) + beta[:, None]
        x = self.query.expand(len(fmri), -1, -1)
        for layer in self.dec:
            x = layer(x, ms)
        out["cond_tokens"] = self.tok_out(x)
        return out


# endregion


# region Frozen encoders and PRISM checkpoints


def encoder_paths(args, subjects, saved=None):
    if args.enc_path:
        return [args.enc_path] * len(subjects)
    if args.enc_dir:
        return [str(Path(args.enc_dir) / f"sub{s[-2:]}_encoder.pt") for s in subjects]
    if not saved or len(saved) != len(subjects):
        raise ValueError("Supply --enc_path or --enc_dir for the frozen encoder weights.")
    return saved


_ENCODER_WRAPPERS = {
    "model",
    "state_dict",
    "model_state_dict",
    "encoder_state_dict",
    "module",
    "_orig_mod",
    "net",
    "network",
    "backbone",
    "transformer",
    "encoder",
    "fmri_encoder",
    "fmri_model",
    "fmri_mae",
    "mae",
    "vit",
    "fmri",
}
_UNUSED_HEADS = ("clip_norm.", "aggregation.")


def _encoder_groups(raw):
    """Group nested state dicts and dotted prefixes without mixing different networks."""
    if not isinstance(raw, Mapping):
        return {}, [f"top-level object type {type(raw).__name__}"]
    pending = [("root", raw)]
    visited = set()
    groups = {}
    examples = []
    while pending:
        location, mapping = pending.pop()
        if id(mapping) in visited:
            continue
        visited.add(id(mapping))
        for name, tensor in mapping.items():
            if not isinstance(name, str):
                continue
            if isinstance(tensor, Mapping) and name in _ENCODER_WRAPPERS:
                pending.append((f"{location}[{name!r}]", tensor))
                continue
            if not torch.is_tensor(tensor):
                continue
            if len(examples) < 4:
                examples.append(f"{name} {tuple(tensor.shape)}")
            # Public UKB weights may use module.transformer.*, MinD-3D++ uses
            # fmri_encoder.*. Preserve one complete namespace for each candidate.
            key = name
            while "." in key and key.partition(".")[0] in _ENCODER_WRAPPERS:
                key = key.partition(".")[2]
            prefix = name[: len(name) - len(key)]
            groups.setdefault((location, prefix), {})[key] = tensor
    if not examples:
        examples = [str(k)[:100] for k in list(raw)[:6]]
    return groups, examples


def _encoder_state(raw, encoder, path):
    """Validate every tensor used in forward_encoder_wo_pred before loading it."""
    expected = encoder.state_dict()
    required = {k: v.shape for k, v in expected.items() if not k.startswith(_UNUSED_HEADS)}
    groups, examples = _encoder_groups(raw)
    matches, reports = [], []
    for (location, prefix), tensors in groups.items():
        found = required.keys() & tensors.keys()
        if not found:
            continue
        source = f"{location}, prefix={prefix!r}"
        missing = [key for key in required if key not in tensors]
        wrong = [
            f"{key} {tuple(tensors[key].shape)} vs expected {tuple(shape)}"
            for key, shape in required.items()
            if key in tensors and tensors[key].shape != shape
        ]
        extra_blocks = sorted(
            {
                k.split(".")[1]
                for k in tensors
                if k.startswith("blocks.")
                and k.split(".")[1].isdigit()
                and int(k.split(".")[1]) >= len(encoder.blocks)
            }
        )
        n = len(found) - len(wrong)
        report = f"{source}, required={n}/{len(required)}"
        if missing:
            report += f", missing={missing[:5]}"
        if wrong:
            report += f", shape mismatch={wrong[:3]}"
        if extra_blocks:
            report += f", extra encoder blocks={extra_blocks[:5]} (check encoder_depth)"
        reports.append((n, report))
        if not (missing or wrong or extra_blocks):
            matches.append((report, tensors))

    if not matches:
        best = max(reports)[1] if reports else f"required=0/{len(required)}"
        raise ValueError(f"{path}: no compatible fMRI encoder. {best}. Key examples: {examples}")
    if len(matches) != 1:
        raise ValueError(
            f"{path}: multiple compatible encoders. Select one: {[r for r, _ in matches]}"
        )
    report, tensors = matches[0]
    # The UKB pretraining file may omit both auxiliary heads. Neither head
    # participates in PRISM's frozen frame encoder.
    state = {
        k: tensors[k] for k in expected if k in tensors and tensors[k].shape == expected[k].shape
    }
    return state, report


def _read_encoder(path, cfg):
    # The full pretraining file can include many GB of optimizer and decoder
    # tensors. Map PyTorch zip checkpoints lazily and only copy the selected ViT.
    file = Path(path).expanduser()
    if not file.is_file():
        raise FileNotFoundError(
            f"{file} missing. Check paths.encoder or paths.encoders in mind3d_pp.yaml."
        )
    # Some PyTorch versions require a string filename when mmap is enabled.
    raw = torch.load(str(file), map_location="cpu", weights_only=True, mmap=is_zipfile(file))
    encoder = fMRI_Encoder(cfg)
    state, report = _encoder_state(raw, encoder, path)
    incompatible = encoder.load_state_dict(state, strict=False)
    missing = [k for k in incompatible.missing_keys if not k.startswith(_UNUSED_HEADS)]
    if missing or incompatible.unexpected_keys:
        raise ValueError(f"{path}: failed to load validated encoder weights: {incompatible}")
    return encoder, report


def load_encoders(paths, repo=None):
    """Load each distinct ViT once, including for a shared UKB checkpoint."""
    cfg = encoder_config(repo)
    cache = {}
    for path in dict.fromkeys(paths):
        cache[path], _ = _read_encoder(path, cfg)
    return [cache[path] for path in paths]


def check_load(model, state, allowed_missing=()):
    result = model.load_state_dict(state, strict=False)
    missing = [
        key for key in result.missing_keys if not key.startswith(("encoders.", *allowed_missing))
    ]
    if missing or result.unexpected_keys:
        raise ValueError(
            f"Checkpoint mismatch. Missing {missing[:5]}, unexpected {result.unexpected_keys[:5]}"
        )


def build_from_ckpt(ck, args):
    """Read both original and cleaned S-3 and A-19 checkpoint dictionaries."""
    state = ck["model"]
    if ck.get("args", {}).get("arch") == "roi_v1":
        from train.roi_model import from_checkpoint
        paths = encoder_paths(args, ck["subs"], ck.get("enc_paths"))
        return from_checkpoint(ck, load_encoders(paths, args.repo))
    if "bank_h" not in state or "app.0.lin.weight" not in state:
        raise ValueError("Expected an fMRI-Prism S-3 or A-19 checkpoint.")
    saved = ck.get("args", {})
    subjects = ck["subs"]
    paths = encoder_paths(args, subjects, ck.get("enc_paths"))
    model = Prism(
        load_encoders(paths, args.repo),
        n_classes=len(ck["classes"]),
        n_subjects=len(subjects),
        bank=state["bank_h"].size(1),
        bank_c=state["bank_lin.weight"].size(0),
        bank_lam=saved.get("bank_lam", 0.9),
        match_in="sem" if "match_h" in state else "bank",
        bank_temp="bank_t" in state,
        bri_head="bri.weight" in state,
        film=bool(saved.get("film", 1)),
        in_norm=bool(saved.get("in_norm", 1)),
        feat_norm="feat_mu" in state,
        vit_lin=state["sem_vred.0.weight"].size(0) if "sem_vred.0.weight" in state else 0,
        n_query=state["query"].size(1),
    )
    check_load(model, state)
    return model


# endregion


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check one frozen fMRI encoder on CPU.")
    parser.add_argument("--check-encoder", type=Path, required=True, metavar="CHECKPOINT")
    parser.add_argument("--config", type=Path, default=ROOT / "mind3d_pp.yaml")
    options = parser.parse_args()
    try:
        loaded, summary = _read_encoder(options.check_encoder, encoder_config(options.config))
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(f"Encoder OK | {options.check_encoder} | {summary}")
