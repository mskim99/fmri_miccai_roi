"""Geometry learning and decoding for V18-A and V18-A+B."""

from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F

REGIONS = ("V1", "V2", "V3", "V4", "LO1", "LO2")


@dataclass
class Bank:
    keys: torch.Tensor  # subject, reference, ROI, slot, width
    labels: torch.Tensor  # [reference, class] training one-hot
    values: torch.Tensor | None  # [reference, 16, 128], A+B only


def center_by_class(profile, eligible, labels):
    """Equivalent to reading V minus each eligible class mean, with zero self weight.

    profile [B,R,T,N]. No test labels, unobserved reference labels or class
    posteriors for the query enter this calculation.
    """
    active = eligible.to(profile.dtype)
    counts = (active @ labels).clamp_min(1)
    mass = (profile @ labels) / counts
    return (profile - mass @ labels.T) * active


class GeometryEncoder(nn.Module):
    def __init__(self, subjects, dim, width):
        super().__init__()
        self.register_buffer("mean", torch.zeros(subjects, 6, 3, 8, dim))
        self.taps = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(dim, elementwise_affine=False),
                nn.Linear(dim, width, bias=False),
                nn.GELU(),
            )
            for _ in range(3)
        )
        self.mix = nn.Linear(3 * width, width, bias=False)
        self.gain = nn.Parameter(torch.zeros(subjects, 6, 1, width))

    def forward(self, local, sid):
        x = local.float() - self.mean[sid]
        taps = [layer(x[:, :, i]) for i, layer in enumerate(self.taps)]
        h = self.mix(torch.cat(taps, -1)) * (1 + self.gain[sid].tanh())
        valid = local.ne(0).flatten(2).any(2)[:, :, None, None]
        return F.normalize(h, dim=-1, eps=1e-6) * valid


class Semantic(nn.Module):
    def __init__(self, subjects, dim, width, classes):
        super().__init__()
        self.register_buffer("mean", torch.zeros(subjects, 257, dim))
        self.register_buffer("std", torch.ones_like(self.mean))
        self.stem = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, width), nn.GELU())
        self.pool = nn.Linear(width, 1)
        self.spatial = nn.Sequential(
            nn.Linear(width, 4), nn.Flatten(1), nn.Linear(4 * 256, width)
        )
        self.heads = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width * 3), nn.Linear(width * 3, classes))
            for _ in range(subjects)
        )

    def forward(self, full, sid):
        z = self.stem((full.float() - self.mean[sid]) / self.std[sid])
        p = z[:, 1:]
        h = torch.cat(
            (z[:, 0], (self.pool(p).softmax(1) * p).sum(1), self.spatial(p)), dim=-1
        )
        return torch.stack([head(h) for head in self.heads], 1)[
            torch.arange(len(h), device=h.device), sid
        ]


class V18(nn.Module):
    def __init__(self, variant, subjects, width=128, dim=1024, tokens=1374, classes=13):
        super().__init__()
        if variant not in ("a", "ab"):
            raise ValueError("Choose a or ab")
        self.variant = variant
        self.width = width
        self.semantic = Semantic(subjects, dim, width, classes)
        self.geometry = GeometryEncoder(subjects, dim, width)
        self.direct = nn.Linear(width, width, bias=False)
        self.readout = nn.Linear(width if variant == "a" else 128, width, bias=False)
        if variant == "ab":
            # Initial 2x4 layout groups the 4x4 DINO grid in vertical pairs.
            start = torch.zeros(8, 16)
            for j in range(16):
                start[(j // 8) * 4 + j % 4, j] = 3
            self.spatial_mix = nn.Parameter(start)
        self.condition = nn.Parameter(torch.randn(classes, width) * 0.02)
        self.position = nn.Parameter(torch.randn(1, 48, width) * 0.1)
        self.queries = nn.Parameter(torch.randn(1, tokens, width) * 0.2)
        self.cross = nn.MultiheadAttention(width, 4, bias=False, batch_first=True)
        self.refine = nn.Sequential(
            nn.Linear(width, width * 2, bias=False),
            nn.GELU(),
            nn.Linear(width * 2, width, bias=False),
        )
        self.output = nn.Linear(width, dim, bias=False)
        self.register_buffer("mean_dino", torch.zeros(tokens, dim))

    def normalize(self, x):
        return F.layer_norm(x, (self.width,), eps=1e-6)

    def read(self, q, sid, bank, eligible):
        """Only subject-matched reference keys. All batch UIDs excluded together."""
        if (
            eligible.ndim != 1
            or len(eligible) != len(bank.labels)
            or not eligible.any()
        ):
            raise ValueError("Need a nonempty, shared eligibility mask")
        if (self.variant == "ab") != (bank.values is not None):
            raise ValueError("Wrong V18 bank type")
        if bank.values is not None:
            v = torch.einsum(
                "tl,nld->ntd", self.spatial_mix.softmax(1), bank.values.float()
            )
        outputs = []
        for sub in range(len(bank.keys)):
            idx = torch.where(sid == sub)[0]
            if not len(idx):
                continue
            k = bank.keys[sub].float()
            scores = torch.einsum("brtd,nrtd->brtn", q[idx], k)
            p = (
                (scores * math.sqrt(self.width))
                .masked_fill(~eligible, -torch.inf)
                .softmax(-1)
            )
            if bank.values is None:
                w = p - eligible.float() / eligible.sum()
                h = torch.einsum("brtn,nrtd->brtd", w, k)
            else:
                w = center_by_class(p, eligible, bank.labels)
                h = torch.einsum("brtn,ntd->brtd", w, v)
            valid = q[idx].abs().sum(-1, keepdim=True) > 0
            outputs.append((idx, p * valid, h * valid, scores.mean((1, 2))))
        order = torch.cat([row[0] for row in outputs]).argsort()
        return tuple(torch.cat([row[i] for row in outputs])[order] for i in (1, 2, 3))

    def encode(self, full, local, sid, bank, eligible):
        q = self.geometry(local, sid)
        profile, value, scores = self.read(q, sid, bank, eligible)
        direct = self.normalize(self.direct(q))
        retrieved = self.normalize(self.readout(value))
        return dict(
            logits=self.semantic(full, sid),
            query=q,
            profile=profile,
            direct=direct,
            retrieved=retrieved,
            fused=direct + retrieved,
            scores=scores,
        )

    def decode(self, fused, category):
        # No bias/position or semantic-only term on the value path. With zero
        # ROI content every category yields exactly the same train-set mean.
        x = fused.flatten(1, 2)
        if category is not None:
            x = x * (1 + self.condition[category.detach()].tanh()[:, None, :])
        query = self.queries.expand(x.shape[0], -1, -1)
        h = self.cross(query, self.normalize(x) + self.position, x, need_weights=False)[
            0
        ]
        return self.mean_dino + self.output(h + self.refine(h))

    def forward(self, full, local, sid, bank, eligible):
        out = self.encode(full, local, sid, bank, eligible)
        out["pred"] = self.decode(out["fused"], out["logits"].detach().argmax(1))
        return out


def geometry_loss(scores, distances, eligible):
    """Listwise KL over same-category non-batch anchors only (others = inf)."""
    # A missing CD row is entirely +inf, including its diagonal. Such a UID
    # still participates in every other loss and in the neural reference bank.
    omitted = (distances == torch.inf).all(dim=1)
    if omitted.any():
        if omitted.all():
            return scores.sum() * 0
        scores, distances = scores[~omitted], distances[~omitted]
    valid = torch.isfinite(distances) & eligible
    n = valid.sum(1, keepdim=True)
    if (n < 2).any():
        raise ValueError("At least two eligible references per class are required")

    def standardized(v):
        v = v.masked_fill(~valid, 0)
        centered = (v - v.sum(1, keepdim=True) / n).masked_fill(~valid, 0)
        sd = ((centered.square().sum(1, keepdim=True) / n) + 1e-10).sqrt()
        return (centered / sd).masked_fill(~valid, -1e4)

    target = standardized(-distances).softmax(1)
    return F.kl_div(standardized(scores).log_softmax(1), target, reduction="batchmean")


def losses(out, target, labels, distances, eligible):
    """One triplet of distinct same-class UIDs per subject, in contiguous order."""
    pred = out["pred"].float()
    delta = pred - target.float()
    mean = delta[:, 5:].mean(1, keepdim=True)
    glob = torch.cat((delta[:, :5], mean), 1).square().mean()
    res = (delta[:, 5:] - mean).square().mean()

    def differences(v):
        patches = v[:, 5:].float()
        patches = patches - patches.mean(1, keepdim=True)
        triple = patches.reshape(-1, 3, patches.shape[1] * patches.shape[2])
        return F.normalize(triple - triple.mean(1, keepdim=True), dim=-1, eps=1e-5)

    cos = (differences(pred) * differences(target)).sum(-1)
    return dict(
        semantic=F.cross_entropy(out["logits"], labels),
        geometry=geometry_loss(out["scores"], distances, eligible),
        glob=glob,
        res=res,
        instance=1 - cos.mean(),
    )
