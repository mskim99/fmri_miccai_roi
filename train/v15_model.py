"""V15. Train the S3/P10 branches together on frozen *full-frame* ViT outputs.

The training process owns the split, encoder cache, targets, and update schedule.
References have the same UID order for all subjects. The dynamically masked ROI
Bank never duplicates the persistent [subject, reference, patch * channel] Bank.
"""

from __future__ import annotations

from math import gcd, log

import torch
from torch import nn
from torch.nn import functional as F

from preprocess import FRAMES


def _zero(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def _unit(rows):
    return F.normalize(rows - rows.mean(-1, keepdim=True), dim=-1)


class _Residual(nn.Module):
    def __init__(self, zero=False):
        super().__init__()
        self.f = nn.Sequential(
            nn.LayerNorm(1024), nn.Linear(1024, 2048), nn.GELU(), nn.Linear(2048, 1024)
        )
        if zero:
            _zero(self.f[-1])

    def forward(self, x):
        return x + self.f(x)


class _TemporalStem(nn.Module):
    """Apply the same temporal depthwise convolution at every patch."""

    def __init__(self):
        super().__init__()
        self.n = nn.LayerNorm(1024)
        self.conv = nn.Conv1d(1024, 1024, 3, padding=1, groups=1024)
        self.out = nn.Linear(1024, 1024)
        self.frame_emb = nn.Embedding(max(FRAMES) + 1, 1024)
        self.register_buffer("frames", torch.tensor(FRAMES), persistent=False)

    def forward(self, x):
        b, t, n, d = x.shape
        h = self.n(x) + self.frame_emb(self.frames)[None, :, None, :]
        h = h.permute(0, 2, 3, 1).reshape(b * n, d, t)
        h = F.gelu(self.conv(h)).reshape(b, n, d, t).permute(0, 3, 1, 2)
        return self.out(h)


class _Readout(nn.Module):
    """Original per-subject semantic and two-component appearance heads."""

    def __init__(self, width, vit_lin):
        super().__init__()
        self.pool = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 1))
        self.clip = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, 1024), nn.GELU(), nn.Linear(1024, 1024)
        )
        self.spatial = nn.Sequential(
            nn.Linear(1024, vit_lin), nn.Flatten(1), _zero(nn.Linear(256 * vit_lin, 1024))
        )
        self.semantic = nn.Sequential(
            _Residual(True), _Residual(True), nn.LayerNorm(1024), nn.Linear(1024, width)
        )
        self.app_norm = nn.LayerNorm(384)
        self.app_map = nn.Sequential(nn.Linear(384, 8), nn.Flatten(1), _zero(nn.Linear(257 * 8, 2)))
        self.app_mlp = nn.Sequential(
            nn.Linear(384, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            _zero(nn.Linear(256, 2)),
        )

    def forward(self, s, spatial, v):
        attn = self.pool(s).float().softmax(1)
        sv = self.clip((attn * s).sum(1)) + self.spatial(spatial)
        h = self.semantic(sv)
        if v is None:  # Bank seeding
            return (h,)
        v = self.app_norm(v)
        return h, F.normalize(sv.float(), dim=-1), self.app_map(v) + self.app_mlp(v.mean(1))


class _DecoderLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.n1 = nn.LayerNorm(width)
        self.n2 = nn.LayerNorm(width)
        self.sa = nn.MultiheadAttention(width, gcd(width, 12), batch_first=True)
        self.ca_s = nn.MultiheadAttention(width, gcd(width, 12), batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width)
        )

    def forward(self, x, memory):
        h = self.n1(x)
        x = x + self.sa(h, h, h, need_weights=False)[0]
        x = x + self.ca_s(self.n2(x), memory, memory, need_weights=False)[0]
        return x + self.ff(x)


class _ROI(nn.Module):
    """Shared profile encoder and A, optionally adding a separate B attention."""

    def __init__(self, variant, k, width, r):
        super().__init__()
        self.enc = nn.Sequential(nn.LayerNorm(k), nn.Linear(k, r), nn.GELU(), nn.LayerNorm(r))
        self.region = nn.Parameter(torch.randn(1, 6, r) * 0.02)
        self.sem_query = nn.Linear(width, r)
        self.aggregate = nn.MultiheadAttention(r, gcd(r, 4), batch_first=True)
        self.film = _zero(nn.Linear(r, width * 2))
        if variant == "ab":
            self.query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, r))
            self.attn = nn.MultiheadAttention(r, gcd(r, 4), batch_first=True)
            self.out = _zero(nn.Linear(r, width))

    def condition(self, residual, semantic):
        z = self.enc(residual) + self.region
        q = self.sem_query(semantic)[:, None]
        pooled = self.aggregate(q, z, z, need_weights=False)[0][:, 0]
        dg, db = self.film(pooled).chunk(2, -1)
        return semantic * dg + db, z

    def refine(self, h, z):
        correction = self.attn(self.query(h), z, z, need_weights=False)[0]
        return h + self.out(correction)


class V15Model(nn.Module):
    """Profiles use perceptive matching in phase 1, semantic matching thereafter."""

    def __init__(
        self,
        variant,
        subjects,
        refs,
        masks,
        *,
        width=768,
        queries=1374,
        bank_c=32,
        roi_width=128,
        vit_lin=32,
    ):
        super().__init__()
        s, k = len(subjects), len(refs)
        if variant not in ("base", "a", "ab"):
            raise ValueError("V15 variant must be base, a or ab")
        if not s or len(set(subjects)) != s or k < 2 or len({x.split("/")[-1] for x in refs}) != k:
            raise ValueError("Require distinct subjects and at least two distinct training UIDs")
        if min(width, queries, bank_c, roi_width, vit_lin) < 1:
            raise ValueError("V15 dimensions must be positive")
        masks = torch.as_tensor(masks, dtype=torch.float32).detach()
        if (
            masks.shape != (s, 6, 256)
            or not masks.isfinite().all()
            or (masks < 0).any()
            or (masks.sum(1) > 1.00001).any()
            or (masks.sum(2) <= 0).any()
        ):
            raise ValueError("Expected six valid, aligned, nonempty soft masks per subject")
        self.variant = variant
        self.bank_c = bank_c
        self.register_buffer("masks", masks.clone())
        self.register_buffer("feat_mu", torch.zeros(s, 257, 1024))
        self.register_buffer("feat_sd", torch.ones(s, 257, 1024))
        self.register_buffer("bank_h", torch.zeros(s, k, 256 * bank_c))
        self.register_buffer("match_h", torch.zeros(s, k, 256))
        self.register_buffer("bank_ok", torch.zeros(s, k, dtype=torch.bool))
        self.temporal = _TemporalStem()
        self.shared = nn.Sequential(
            _Residual(), nn.LayerNorm(1024), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 1024)
        )
        self.readout = nn.ModuleList(_Readout(width, vit_lin) for _ in subjects)
        self.bank_lin = nn.Linear(256, bank_c)
        self.bank_bn = nn.BatchNorm1d(bank_c)
        # The semantic representation changes throughout joint training. Normalize
        # per example rather than fitting frozen P10 semantic statistics once.
        self.match = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256))
        self.bank_t = nn.Parameter(torch.tensor(log(0.07)))
        self.subj_proj = nn.Sequential(nn.Linear(k, 256), nn.LayerNorm(256), nn.GELU())
        self.subj_cls = nn.Linear(256, s)
        self.film = _zero(nn.Linear(256, 2 * width))
        self.type_emb = nn.Parameter(torch.zeros(1, width))
        self.query = nn.Parameter(torch.randn(1, queries, width) * 0.02)
        self.dec = nn.ModuleList(_DecoderLayer(width) for _ in range(2))
        self.tok_out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1024))
        # Instantiate optional parameters last for identical initial backbone weights.
        self.roi = None if variant == "base" else _ROI(variant, k, width, roi_width)

    @torch.no_grad()
    def set_stats(self, mean, sd):
        for tensor, dest in ((mean, self.feat_mu), (sd, self.feat_sd)):
            t = torch.as_tensor(tensor, dtype=torch.float32)
            if (
                t.shape != dest.shape
                or not t.isfinite().all()
                or (dest is self.feat_sd and (t <= 0).any())
            ):
                raise ValueError("Expected finite train-only ViT mean and positive SD [S,257,1024]")
            dest.copy_(t)

    def _pairs(self, subject, bank_idx, *, unseen=False):
        if subject.ndim != 1 or not len(subject) or bank_idx.shape != subject.shape:
            raise ValueError("Expected a vector of subject and reference indices")
        if subject.dtype != torch.long or bank_idx.dtype != torch.long:
            raise ValueError("Use torch.long for subject and reference indices")
        pairs = list(map(tuple, torch.stack((subject, bank_idx), 1).tolist()))
        s, k = self.bank_ok.shape
        if any(not (0 <= si < s and (-1 if unseen else 0) <= idx < k) for si, idx in pairs):
            raise ValueError("Invalid index. Use -1 only for unseen UIDs during evaluation.")
        return pairs

    def _features(self, tokens, subject, pairs, seeding=False):
        if tokens.shape != (len(subject), len(FRAMES), 257, 1024):
            raise ValueError("Use cached [B,6,257,1024] ViT features including CLS")
        x = (tokens.float() - self.feat_mu[subject, None]) / self.feat_sd[subject, None]
        mixed = self.shared(self.temporal(x))
        s, v, p = mixed.split((384, 384, 256), dim=-1)
        st, spatial = s[:, :, 1:].mean(1), x[:, :, 1:].mean(1)
        appearance = None if seeding else v.mean(1)
        # Route all readouts once per subject and then restore the input ordering.
        groups = {}
        for i, (si, _) in enumerate(pairs):
            groups.setdefault(si, []).append(i)
        parts, order = [], []
        for si, ids in groups.items():
            idx = torch.tensor(ids, device=subject.device)
            parts.append(
                self.readout[si](
                    st[idx], spatial[idx], None if appearance is None else appearance[idx]
                )
            )
            order.append(idx)
        inv = torch.cat(order).argsort()
        outputs = [torch.cat(chunks)[inv] for chunks in zip(*parts)]
        with torch.autocast(tokens.device.type, enabled=False):
            b, t = p.shape[:2]
            patch = self.bank_lin(p[:, :, 1:].float())
            patch = self.bank_bn(patch.flatten(0, 2)).reshape(b, t, 256, self.bank_c)
            cur = patch.mean(1).flatten(1)
            matched = self.match(outputs[0].float())
        return cur, matched, outputs

    @torch.no_grad()
    def seed_bank(self, tokens, subject, bank_idx):
        """Write one batch of aligned training references before optimization."""
        if self.training:
            raise RuntimeError("Use model.eval() to seed the initial Bank")
        pairs = self._pairs(subject, bank_idx)
        if len(set(pairs)) != len(pairs) or self.bank_ok[subject, bank_idx].any():
            raise ValueError("Cannot seed from validation or overwrite a seeded row")
        cur, matched, _ = self._features(tokens, subject, pairs, seeding=True)
        self.bank_h[subject, bank_idx] = cur
        self.match_h[subject, bank_idx] = matched
        self.bank_ok[subject, bank_idx] = True

    @torch.no_grad()
    def update_bank(self, out, subject, bank_idx):
        """After backward, EMA-update detached training rows in both reference banks."""
        if not self.training:
            raise RuntimeError("Cannot update references during evaluation")
        pairs = self._pairs(subject, bank_idx)
        unique = len(set(pairs)) == len(pairs)
        for table, key in ((self.bank_h, "bank_cur"), (self.match_h, "match_cur")):
            if unique:
                table[subject, bank_idx] = torch.lerp(
                    table[subject, bank_idx], out[key].float(), 0.1
                )
            else:
                # A microbatch can straddle an epoch. Honor sampler order on repeats.
                for row, pair in enumerate(pairs):
                    table[pair].lerp_(out[key][row].float(), 0.1)

    def _profiles(self, cur, matched, subject, bank_idx, phase):
        # Unit-normalize *before* spatial masking. Do not retain a [S,6,K,256,C]
        # tensor or materialize K x K Gram matrices. All matching stays in FP32.
        u = _unit(self.bank_h)
        s, k, _ = u.shape
        rows = torch.arange(len(cur), device=cur.device)
        q = _unit(cur)
        if phase == 1:
            query, ref, tau = q, u, q.new_ones(())
        else:
            query, ref, tau = (
                _unit(matched),
                _unit(self.match_h),
                self.bank_t.exp().clamp(0.01, 1.0),
            )
        scores = (query @ ref.flatten(0, 1).T).reshape(len(cur), s, k)[rows, subject]
        own = torch.arange(k, device=cur.device)[None] == bank_idx[:, None]
        w = (scores / tau).masked_fill(own, -torch.inf).softmax(-1)

        # The same semantic distribution is applied to all subject banks.
        expectation = torch.einsum("bk,skd->bsd", w, u)
        all_profiles = torch.einsum("bsd,skd->bsk", expectation, u)
        mine = all_profiles[rows, subject]
        profile = mine if s == 1 else mine - (all_profiles.sum(1) - mine) / (s - 1)
        profile = profile.masked_fill(own, 0.0)

        roi = None
        if self.roi is not None and phase >= 2:
            # (q - wᵀU) M Uᵀ equals q_r U_rᵀ - wᵀ U_r U_rᵀ for U_r = U sqrt(M).
            diff = (q - expectation[rows, subject]).reshape(-1, 256, self.bank_c)
            weighted = (diff[:, None] * self.masks[subject, :, :, None]).flatten(2)
            values = weighted @ u.flatten(0, 1).T
            roi = values.view(len(cur), 6, s, k).transpose(1, 2)[rows, subject]
            roi = roi.masked_fill(own[:, None], 0.0)
        return profile, roi, w, tau

    def forward(self, tokens, subject, bank_idx, phase):
        if phase not in (1, 2, 3):
            raise ValueError("V15 phase must be 1, 2 or 3")
        pairs = self._pairs(subject, bank_idx, unseen=not self.training)
        cur, matched, (sem, clip, app) = self._features(tokens, subject, pairs)
        with torch.autocast(tokens.device.type, enabled=False):
            profile, residual, weights, tau = self._profiles(cur, matched, subject, bank_idx, phase)
            sub = self.subj_proj(profile)
        g, b = self.film(sub).chunk(2, -1)
        m = sem + self.type_emb
        memory = m * (1 + g) + b
        if residual is not None:
            delta, z = self.roi.condition(residual, m)
            memory = memory + delta
        h = self.query.expand(len(tokens), -1, -1)
        for layer in self.dec:
            h = layer(h, memory[:, None])
        if self.variant == "ab" and phase == 3:
            h = self.roi.refine(h, z)
        w = weights.detach()
        return {
            "cond_tokens": self.tok_out(h),
            "app": app,
            "sem_clip": clip,
            "subj_logit": self.subj_cls(sub),
            "bank_cur": cur.detach(),
            "match_cur": matched.detach(),
            "bank_p": profile,
            "roi_residual": residual,
            "weights": w,
            "tau": tau.detach(),
            "w_max": w.amax(-1).mean(),
            "w_ent": -(w * w.clamp_min(1e-30).log()).sum(-1).mean(),
        }
