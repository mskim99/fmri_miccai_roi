"""Feature evaluation and internal diagnostics over existing test DINO targets.

The primary scores follow V17. Predictions are first quantized to FP16.
Global MSE covers the CLS, four registers, and mean patch. Residual MSE
covers spatially centered patches. R@1 uses fractional credit for exact
ties. Undefined quantities are left empty. Top1 always refers to the
original semantic classifier, even in the oracle arm.

All distances use the upper triangle in cohort order within each synset.
Only one category of spatial features is converted to FP32 at a time.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from preprocess import SYN, is_component
from .stats import interval_estimator, rsa


ROI_NAMES = ("V1", "V2", "V3", "V4", "LO1", "LO2")
PREFIX = 5
SCORES = (
    "cls_cos",
    "cls_R1",
    "within_cls_R1",
    "glob_mse",
    "res_mse",
    "top1",
    "within_res_R1",
)
ALIGNMENT = ("direction_cos", "signed_projection", "norm_ratio")


def _csv(path, rows):
    if not rows:
        return
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        for row in rows:
            wr.writerow(
                {
                    k: None
                    if isinstance(v, (float, np.floating)) and not np.isfinite(v)
                    else v
                    for k, v in row.items()
                }
            )


def _summary(rows, factors, fields):
    groups = defaultdict(list)
    for item in rows:
        key = tuple(item[k] for k in factors)
        groups[item["subject"], key].append(item)
        groups["MEAN", key].append(item)
    out = []
    for (sub, key), items in groups.items():
        row = dict(subject=sub, **dict(zip(factors, key)), n=len(items))
        for field in fields:
            valid = [r[field] for r in items if r[field] is not None]
            row[field] = float(np.mean(valid)) if valid else None
            row[field + "_n"] = len(valid)
        out.append(row)
    return out


def _hit(similarity, pos):
    if len(similarity) < 2 or not np.isfinite(similarity).all():
        return None
    tied = similarity == similarity.max()
    return float(tied[pos] / tied.sum())


def _unit(x):
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norms, out=np.full_like(x, np.nan), where=norms > 0)


def _gram(x, y=None, anchor=False):
    """Pairwise mean products in bounded FP64 blocks, including for memmaps."""
    a = x.reshape(len(x), -1)
    b = y.reshape(len(y), -1) if y is not None else None
    gram = np.zeros((len(a), len(a)), dtype=np.float64)
    for start in range(0, a.shape[1], 32768):
        chunk = a[:, start : start + 32768].astype(np.float64)
        if anchor:
            chunk -= chunk[0].copy()
        other = chunk if b is None else b[:, start : start + 32768].astype(np.float64)
        # Uniform reduction order preserves exact ties even on BLAS kernels
        # that handle the final row/column with a different instruction path.
        gram += np.einsum("id,jd->ij", chunk, other)
    if not a.shape[1] or not np.isfinite(gram).all():
        raise ValueError("Invalid feature distances")
    return gram / a.shape[1]


def _contrast(g):
    i, j = np.triu_indices(len(g), 1)
    return (g[i, i] - g[i, j]) + (g[j, j] - g[j, i])


def _dist(x):
    return np.maximum(_contrast(_gram(x, anchor=True)), 0)


def _stage_distances(name, array, group):
    # Only explicit [N,6,...,...] tensors have an ROI axis. E.g. [N,6,D]
    # may be tokens. Average six per-ROI squared distances for the ALL row.
    if array.ndim >= 4 and array.shape[1] == len(ROI_NAMES):
        pooled = []
        for k, roi in enumerate(ROI_NAMES):
            d = _dist(array[group, k])
            yield (name, roi), d
            pooled.append(d)
        yield (name, "ALL"), np.mean(pooled, axis=0)
    else:
        yield (name, "ALL"), _dist(array[group])


def _patches(values):
    p = values[:, PREFIX:]
    return (p - p.mean(axis=1, keepdims=True)).reshape(len(values), -1)


def _errors(pred, target):
    # Compute each delta in FP32, before spatial centering, as in V17.
    delta = pred - target
    p = delta[PREFIX:]
    m = p.mean(0, keepdims=True)
    g = np.concatenate([delta[:PREFIX], m])
    p -= m
    return float(np.mean(g * g)), float(np.mean(p * p))


def _predict_group(
    prediction,
    group,
    target,
    patches,
    target_gram,
    gallery,
    classes,
    syn,
    uids,
    class_order,
    sub,
    arm,
    details,
    align,
):
    pred = prediction[group]
    if pred.dtype != np.float16:
        if np.max(np.abs(pred)) > np.finfo(np.float16).max:
            raise ValueError(f"Prediction exceeds FP16 range: {sub}/{arm}/{syn}")
        pred = pred.astype(np.float16)
    pred = pred.astype(np.float32)
    if not np.isfinite(pred).all():
        raise ValueError(f"Invalid prediction: {sub}/{arm}/{syn}")

    cls_sim = np.einsum("id,jd->ij", _unit(pred[:, 0].astype(np.float64)), gallery)
    query = _patches(pred)
    gg = _gram(query)
    xy = _gram(query, patches)
    denom = np.sqrt(gg.diagonal()[:, None] * target_gram.diagonal()[None, :])
    sim = np.divide(xy, denom, out=np.full_like(xy, np.nan), where=denom > 0)
    sim = np.clip(sim, -1, 1)
    for pos, i in enumerate(group):
        glob, res = _errors(pred[pos], target[pos])
        cosine = float(np.clip(cls_sim[pos, i], -1, 1))
        predicted = class_order[classes[i]]
        details.append(
            dict(
                subject=sub,
                synset=syn,
                uid=uids[i],
                intervention=arm,
                pred_synset=predicted,
                top1=int(predicted == syn),
                cls_cos=cosine if np.isfinite(cosine) else None,
                cls_R1=_hit(cls_sim[pos], i),
                within_cls_R1=_hit(cls_sim[pos, group], pos),
                glob_mse=glob,
                res_mse=res,
                within_res_R1=_hit(sim[pos], pos),
            )
        )
    if align is None:
        return None
    # Dot product of two object differences, not similarity of their means.
    # A vanished prediction difference gives zero projection but undefined angle.
    dp = np.maximum(_contrast(gg), 0)
    dt = np.maximum(_contrast(target_gram), 0)
    dot = _contrast(xy)
    for k, (a, b) in enumerate(zip(*np.triu_indices(len(group), 1))):
        i, j = group[a], group[b]
        angle = None
        if dp[k] > 0 and dt[k] > 0:
            angle = float(np.clip(dot[k] / np.sqrt(dp[k] * dt[k]), -1, 1))
        same = classes[i] == classes[j]
        stratum = (
            ("both_correct" if class_order[classes[i]] == syn else "same_wrong")
            if same
            else "different"
        )
        align.append(
            dict(
                subject=sub,
                intervention=arm,
                synset=syn,
                uid_i=uids[i],
                uid_j=uids[j],
                semantic_pair=stratum,
                direction_cos=angle,
                signed_projection=float(dot[k] / dt[k]) if dt[k] > 0 else None,
                norm_ratio=float(np.sqrt(dp[k] / dt[k])) if dt[k] > 0 else None,
            )
        )
    return dp


def _paired_gain(rows, fields, describe):
    """Positive gain favors full. Subtract matched observations before pooling."""

    def key(row):
        return (
            row["subject"],
            row["synset"],
            row.get("uid"),
            row.get("uid_i"),
            row.get("uid_j"),
        )

    baseline = {key(r): r for r in rows if r["intervention"] == "full"}
    changes = defaultdict(lambda: defaultdict(list))
    for item in rows:
        arm = item["intervention"]
        if arm == "full":
            continue
        full = baseline[key(item)]
        for field in fields:
            by_class = changes[arm, field]
            if full[field] is None or item[field] is None:
                continue
            sign = -1 if field.endswith("_mse") else 1
            by_class[item["synset"]].append(sign * (full[field] - item[field]))
    out = []
    for (arm, field), by_class in changes.items():
        gain, n, lo, hi = describe([np.mean(values) for values in by_class.values()])
        out.append(
            dict(
                candidate="full",
                reference=arm,
                metric=field,
                gain=gain,
                n_categories=n,
                n_matched=sum(map(len, by_class.values())),
                low95=lo,
                high95=hi,
            )
        )
    return out


def score(
    folder: Path,
    subjects,
    keys,
    truth,
    runs,
    diagnostics=False,
    cd=None,
    draws=5000,
    seed=42,
):
    """Score V18 runs in test-key order without running the model or reading a mesh.

    A run supplies logits [N,C], pred [N,T,D] and optionally ordered stages
    [N,...] and arms [N,T,D]. The supplied GT_CD matrix is in test-key order.
    Subject-specific reports and a pooled summary are written to a fresh folder.
    """
    subjects, runs = list(subjects), list(runs)
    n = len(keys)
    if (
        not subjects
        or len(runs) != len(subjects)
        or len(set(subjects)) != len(subjects)
        or "MEAN" in subjects
    ):
        raise ValueError("Supply one run per distinct subject. MEAN is reserved.")
    if (
        not n
        or truth.ndim != 3
        or truth.shape[0] != n
        or truth.shape[1] <= PREFIX
        or not truth.shape[2]
    ):
        raise ValueError("Expected DINO [N, 5+patches, D] with one row per test key")
    uids, labels = [], []
    for key in keys:
        synset, _, uid = key.partition("/")
        if synset not in SYN or not is_component(uid) or uid in uids:
            raise ValueError(f"Invalid or duplicate test key: {key!r}")
        uids.append(uid)
        labels.append(synset)
    synsets = sorted(set(labels))
    groups = [np.flatnonzero(np.asarray(labels) == syn) for syn in synsets]
    if cd is not None:
        cd = np.asarray(cd)
    if cd is not None and cd.shape != (n, n):
        raise ValueError("Expected GT_CD [N,N] in test-key order")
    gallery = _unit(truth[:, 0].astype(np.float64))
    if not np.isfinite(gallery).all():
        raise ValueError("Non-finite or zero GT CLS")

    class_order = SYN
    if runs[0]["logits"].shape == (n, len(synsets)):
        class_order = synsets
    stages = list(runs[0].get("stages", {})) if diagnostics else []
    arms = list(runs[0].get("arms", {})) if diagnostics else []
    if (
        "full" in arms
        or "pred" in stages
        or any(name.startswith("pred/") for name in stages)
    ):
        raise ValueError("Reserved full arm or pred stage name")
    classes = []
    for sub, run in zip(subjects, runs):
        logits = run["logits"]
        if logits.shape != (n, len(class_order)) or not np.isfinite(logits).all():
            raise ValueError(f"Invalid logits for {sub}")
        classes.append(logits.argmax(axis=1))
        if run["pred"].shape != truth.shape:
            raise ValueError(f"Invalid prediction shape for {sub}")
        if not diagnostics:
            continue
        if list(run.get("stages", {})) != stages or set(run.get("arms", {})) != set(
            arms
        ):
            raise ValueError(
                "Stage order and intervention names must agree across subjects"
            )
        for name in stages:
            values = run["stages"][name]
            if (
                values.ndim < 2
                or len(values) != n
                or values.shape != runs[0]["stages"][name].shape
            ):
                raise ValueError(f"Stage shape mismatch for {sub}/{name}")
        for name in arms:
            if run["arms"][name].shape != truth.shape:
                raise ValueError(f"Intervention shape mismatch for {sub}/{name}")

    details, align = [], []
    panel = defaultdict(lambda: [[] for _ in synsets])
    refs = defaultdict(list)
    for c, (syn, group) in enumerate(zip(synsets, groups)):
        target = truth[group].astype(np.float32, copy=False)
        if not np.isfinite(target).all():
            raise ValueError(f"Non-finite DINO target for {syn}")
        patches = _patches(target)
        target_gram = _gram(patches)
        if diagnostics:
            refs["DINO"].append(np.maximum(_contrast(target_gram), 0))
            if cd is not None:
                block = cd[np.ix_(group, group)]
                if (
                    not np.allclose(block, block.T)
                    or not np.isfinite(block).all()
                    or np.any(block < 0)
                ):
                    raise ValueError(f"Invalid GT_CD block for {syn}")
                refs["GT_CD"].append(block[np.triu_indices(len(group), 1)])
        for sid, (sub, run) in enumerate(zip(subjects, runs)):
            for name in stages:
                for key, distances in _stage_distances(
                    name, run["stages"][name], group
                ):
                    panel[key][c].append(distances)
            for arm in ["full", *arms]:
                p = run["pred"] if arm == "full" else run["arms"][arm]
                dist = _predict_group(
                    p,
                    group,
                    target,
                    patches,
                    target_gram,
                    gallery,
                    classes[sid],
                    syn,
                    uids,
                    class_order,
                    sub,
                    arm,
                    details,
                    align if diagnostics else None,
                )
                if diagnostics:
                    name = "pred" if arm == "full" else "pred/" + arm
                    panel[name, "ALL"][c].append(dist)

    tables = {
        "summary": _summary(details, ("intervention",), SCORES),
        "per_uid": details,
    }
    if diagnostics:
        describe = interval_estimator(draws, seed)
        # Follow actual model edges. Direct and retrieved are parallel branches.
        if {"query", "profile", "direct", "retrieved", "fused"}.issubset(stages):
            taps = [s for s in stages if s.startswith("vit_")]
            transitions = list(zip(taps, taps[1:]))
            transitions.extend((s, "query") for s in taps)
            transitions.extend(
                [
                    ("query", "profile"),
                    ("query", "direct"),
                    ("profile", "retrieved"),
                    ("direct", "fused"),
                    ("retrieved", "fused"),
                    ("fused", "pred"),
                ]
            )
        else:
            transitions = list(zip(stages, stages[1:] + ["pred"]))
        transitions.extend(("pred/" + arm, "pred") for arm in arms)
        tables["rsa"], tables["rsa_categories"], tables["rsa_changes"] = rsa(
            panel,
            refs,
            subjects,
            synsets,
            transitions,
            describe,
        )
        tables["alignment_pairs"] = align
        tables["alignment"] = _summary(align, ("intervention",), ALIGNMENT)
        tables["alignment_by_semantic"] = _summary(
            align, ("intervention", "semantic_pair"), ALIGNMENT
        )
        tables["paired_gain"] = _paired_gain(
            details, ("within_cls_R1", "within_res_R1", "res_mse", "glob_mse"), describe
        ) + _paired_gain(align, ("direction_cos",), describe)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        _csv(folder / (name + ".csv"), rows)
    return next(
        row
        for row in tables["summary"]
        if row["subject"] == "MEAN" and row["intervention"] == "full"
    )
