"""Train-only DINO templates and paired object diagnostics for ROI-Prism.

Inputs are the raw exported token arrays. A template averages corresponding
token positions over distinct training objects, preserving the spatial grid.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from preprocess import SYN, is_component
from train.g33_feat import read_dino

GLOBAL = 5  # CLS and four register tokens
TEMPLATES = ("predicted", "oracle")
BASELINES = ("global", *TEMPLATES)
BRANCHES = ("glob", "res")


@dataclass(frozen=True)
class CategoryMeans:
    global_mean: np.ndarray
    by_category: dict[str, np.ndarray]
    counts: dict[str, int]
    fit_uids: frozenset[str]


def _objects(keys):
    items = []
    seen = set()
    for key in keys:
        parts = key.split("/")
        if (
            len(parts) != 2
            or parts[0] not in SYN
            or not is_component(parts[1])
            or len(key.split()) != 1
            or key != key.strip()
        ):
            raise ValueError(f"Expected known synset/uid, got {key!r}")
        synset, uid = parts
        if uid in seen:
            raise ValueError(f"Duplicate UID {uid}")
        seen.add(uid)
        items.append((synset, uid))
    if not items:
        raise ValueError("Empty UID list")
    return items


def build_means(fit_keys, dino_dir, excluded_uids):
    """Fit once across subjects. Pass all test and validation UIDs as exclusions."""
    groups = defaultdict(list)
    if isinstance(excluded_uids, str):
        raise ValueError("Pass a collection of bare UIDs for exclusions")
    excluded = set(excluded_uids)
    if any(not is_component(uid) or uid.split() != [uid] for uid in excluded):
        raise ValueError("Use bare UIDs for exclusions")
    for synset, uid in _objects(fit_keys):
        if uid in excluded:
            raise ValueError(f"Held-out or test UID {uid} in template training set")
        groups[synset].append(uid)

    # Only two FP64 running sums and one FP32 template per category are retained.
    dino_dir = Path(dino_dir)
    total = None
    templates = {}
    counts = {}
    for synset, uids in groups.items():
        subtotal = None
        for uid in uids:
            tokens = read_dino(dino_dir / f"{uid}.npy", mmap=True)
            if subtotal is None:
                subtotal = tokens.astype(np.float64, subok=False)
            else:
                subtotal += tokens
        if total is None:
            total = subtotal.copy()
        else:
            total += subtotal
        counts[synset] = len(uids)
        subtotal /= len(uids)
        templates[synset] = subtotal.astype(np.float32)
    fit_uids = frozenset(uid for uids in groups.values() for uid in uids)
    total /= len(fit_uids)
    return CategoryMeans(total.astype(np.float32), templates, counts, fit_uids)


def _split(work):
    if work.ndim != 2 or work.shape[0] <= GLOBAL or not work.shape[1]:
        raise ValueError("Expected one [5 + patches, channels] DINO array")
    patches = work[GLOBAL:]
    mean = patches.mean(axis=0, keepdims=True)
    glob = np.concatenate((work[:GLOBAL], mean), axis=0)
    patches -= mean
    return glob, patches


def decompose(tokens):
    """Return six global slots and centered patches as FP32 without mutating tokens."""
    return _split(np.array(tokens, dtype=np.float32, copy=True))


def errors(pred, gt):
    """Match train.v4_decoder.branch_losses and evaluate_features_compat.errors."""
    if np.shape(pred) != np.shape(gt):
        raise ValueError("Expected matching prediction and target shapes")
    glob, patches = _split(np.subtract(pred, gt, dtype=np.float32))
    np.square(patches, out=patches)
    return float(np.mean(glob * glob)), float(patches.mean())


def _ratios(row):
    """Measure relative error and distance from each template separately."""
    for baseline in BASELINES:
        for branch in BRANCHES:
            ref = row[f"{baseline}_{branch}_mse"]
            row[f"gain_vs_{baseline}_{branch}"] = (
                None if ref is None or ref == 0 else 1 - row[f"model_{branch}_mse"] / ref
            )
            if baseline in TEMPLATES:
                distance = row[f"model_to_{baseline}_{branch}_mse"]
                row[f"deviation_ratio_{baseline}_{branch}"] = (
                    None if ref is None or ref == 0 else distance / ref
                )


def unit_residual(tokens):
    """Full-resolution spatial cosine vector shared by saved and replayed predictions."""
    _, patches = decompose(tokens)
    vector = patches.ravel()
    norm = np.linalg.norm(vector)
    if norm == 0:
        return None
    vector /= norm
    return vector


def _retrieve_group(group, pred_dir, gt_dir):
    """Rank a query against all same-synset references, one subject at a time."""
    n = len(group)
    if n < 2:
        return
    names = [row["uid"] + ".npy" for row in group]
    scores = np.full((n, n), np.nan)
    # Bound the reference block to eight full patch grids, even for skewed splits.
    for start in range(0, n, 8):
        refs = names[start : start + 8]
        for j, name in enumerate(refs):
            vec = unit_residual(read_dino(gt_dir / name))
            if vec is None:
                return  # No comparable cosine ranking for this complete candidate set.
            if j == 0:
                block = np.empty((len(refs), vec.size), dtype=np.float32)
            block[j] = vec
        for i, name in enumerate(names):
            query = unit_residual(read_dino(pred_dir / name))
            if query is not None:
                scores[i, start : start + len(refs)] = np.einsum(
                    "ij,j->i", block, query, dtype=np.float64
                )
    np.clip(scores, -1, 1, out=scores)
    for i, (row, sims) in enumerate(zip(group, scores)):
        if np.isnan(sims).any():
            continue
        tied = sims == sims.max()
        row["within_res_R1"] = float(tied[i] / tied.sum())
        row["within_res_chance"] = 1 / n
        row["within_res_margin"] = float(sims[i] - np.delete(sims, i).max())


def evaluate_category(means, keys, pred_dir, gt_dir, logits, *, retrieval=True):
    """Score one subject. Both directories must contain <uid>.npy.

    The caller verifies ordered UID and SYN metadata before passing logits.
    None explicitly disables the semantic baseline.
    """
    objects = _objects(keys)
    if logits is not None:
        logits = np.asarray(logits)
        if logits.shape != (len(objects), len(SYN)) or not np.isfinite(logits).all():
            raise ValueError("Expected one finite row of semantic logits per UID in SYN order")
        predictions = [SYN[i] for i in logits.argmax(axis=1)]
    else:
        predictions = [None] * len(objects)

    categories = {s for s, _ in objects} | {s for s in predictions if s is not None}
    missing = categories.difference(means.by_category)
    if missing:
        raise ValueError(f"Missing training template for category {min(missing)}")
    overlap = means.fit_uids.intersection(uid for _, uid in objects)
    if overlap:
        raise ValueError(f"Evaluation UID {min(overlap)} overlaps template training set")

    pred_dir, gt_dir = Path(pred_dir), Path(gt_dir)
    groups = defaultdict(list)
    rows = []
    for (synset, uid), predicted in zip(objects, predictions):
        source, target = pred_dir / f"{uid}.npy", gt_dir / f"{uid}.npy"
        if source.samefile(target):
            raise ValueError(f"Prediction and reference are the same file for {uid}")
        pred, gt = read_dino(source), read_dino(target)
        row = dict(
            key=f"{synset}/{uid}",
            uid=uid,
            synset=synset,
            pred_synset=predicted,
            semantic_top1=None if predicted is None else int(synset == predicted),
        )
        row["model_glob_mse"], row["model_res_mse"] = errors(pred, gt)
        row["global_glob_mse"], row["global_res_mse"] = errors(means.global_mean, gt)
        templates = {"predicted": predicted, "oracle": synset}
        distances = {None: ((None, None), (None, None))}
        for label, category in templates.items():
            if category not in distances:
                template = means.by_category[category]
                distances[category] = (errors(template, gt), errors(pred, template))
            ref_error, pred_error = distances[category]
            row[f"{label}_glob_mse"], row[f"{label}_res_mse"] = ref_error
            row[f"model_to_{label}_glob_mse"], row[f"model_to_{label}_res_mse"] = pred_error
        # Law of cosines in the spatially centered 37x37 DINO space.
        a = row["model_to_oracle_res_mse"]
        b = row["oracle_res_mse"]
        m = row["model_res_mse"]
        row["instance_cos"] = (
            float(np.clip((a + b - m) / (2 * np.sqrt(a * b)), -1, 1)) if a > 0 and b > 0 else None
        )
        row["beats_oracle_res"] = int(m < b)
        _ratios(row)
        row.update(within_res_R1=None, within_res_chance=None, within_res_margin=None)
        rows.append(row)
        groups[synset].append(row)
    if retrieval:
        for group in groups.values():
            _retrieve_group(group, pred_dir, gt_dir)
    return rows


def summarize_category(rows):
    """Micro-average scores. Both gain and deviation use ratios of paired MSE means."""
    rows = list(rows)
    if not rows:
        raise ValueError("Empty evaluation")
    if len({row["semantic_top1"] is None for row in rows}) > 1:
        raise ValueError("Cannot pool evaluations with and without semantic logits")

    def mean(field):
        values = [row[field] for row in rows if row[field] is not None]
        return float(np.mean(values)) if values else None

    summary = dict(n=len(rows), semantic_top1=mean("semantic_top1"))
    for label in ("model", *BASELINES, "model_to_predicted", "model_to_oracle"):
        for branch in BRANCHES:
            field = f"{label}_{branch}_mse"
            summary[field] = mean(field)
    _ratios(summary)
    summary["within_res_n"] = sum(row["within_res_R1"] is not None for row in rows)
    for field in ("within_res_R1", "within_res_chance", "within_res_margin"):
        summary[field] = mean(field)
    if "instance_cos" in rows[0]:
        summary["instance_cos"] = mean("instance_cos")
        summary["beats_oracle_res"] = mean("beats_oracle_res")
        summary["retrievable_uids"] = len(
            {r["uid"] for r in rows if r["within_res_R1"] is not None}
        )
        # Ties get fractional R@1 credit but are not unique identification.
        summary["identified_uids"] = len({r["uid"] for r in rows if r["within_res_R1"] == 1})
    return summary
