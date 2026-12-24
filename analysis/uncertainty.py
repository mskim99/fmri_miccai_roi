"""Descriptive, category-stratified paired bootstrap for the evaluated subjects."""

from collections import defaultdict

import numpy as np

from analysis.category_baseline import BASELINES, BRANCHES


def paired_intervals(rows, *, draws=2000, seed=42):
    """Sample objects within synset, treating all subjects for one UID as a block.

    The same sample indices apply to each paired model and baseline measurement.
    The subjects, category counts and retrieval gallery are held fixed.
    """
    by_uid = defaultdict(dict)
    subjects = set()
    for row in rows:
        sub = row["subject"]
        group = by_uid[row["uid"]]
        if sub in group:
            raise ValueError("Duplicate subject/UID score")
        if group and row["synset"] != next(iter(group.values()))["synset"]:
            raise ValueError("Inconsistent labels for shared UID")
        group[sub] = row
        subjects.add(sub)
    if not by_uid or any(set(group) != subjects for group in by_uid.values()):
        raise ValueError("Need complete matched UID sets across subjects")
    matched = [list(group.values()) for group in by_uid.values()]
    labels = np.array([items[0]["synset"] for items in matched])
    rng = np.random.default_rng(seed)
    blocks = []
    for synset in np.unique(labels):
        index = np.flatnonzero(labels == synset)
        blocks.append(rng.choice(index, size=(draws, len(index)), replace=True))
    indices = np.concatenate(blocks, axis=1)

    def totals(field):
        values = np.array([[x[field] for x in block] for block in matched], dtype=np.float64)
        return np.nansum(values, axis=1), np.isfinite(values).sum(axis=1)

    intervals = []

    def add(name, num, den, *, gain=False):
        # Use the ratio of totals rather than the average of per-object ratios.
        numer = num[indices].sum(axis=1)
        denom = den[indices].sum(axis=1)
        keep = denom > 0
        if not keep.any() or den.sum() == 0:
            return
        point = num.sum() / den.sum()
        scores = numer[keep] / denom[keep]
        if gain:
            scores = 1 - scores
            point = 1 - point
        lo, hi = np.quantile(scores, [0.025, 0.975])
        intervals.append(
            dict(
                metric=name,
                estimate=float(point),
                lo95=float(lo),
                hi95=float(hi),
                n_uids=len(labels),
                n_subjects=len(subjects),
                valid_draws=int(keep.sum()),
                draws=draws,
                seed=seed,
            )
        )

    for baseline in BASELINES:
        for branch in BRANCHES:
            pred, n = totals(f"model_{branch}_mse")
            ref, k = totals(f"{baseline}_{branch}_mse")
            if k.sum() == 0:
                continue
            if not np.array_equal(n, k):
                raise ValueError("Inconsistent MSE availability")
            add(f"gain_vs_{baseline}_{branch}", pred, ref, gain=True)
    hits, n = totals("within_res_R1")
    chance, k = totals("within_res_chance")
    if not np.array_equal(n, k):
        raise ValueError("Inconsistent retrieval availability")
    add("within_res_R1_minus_chance", hits - chance, n)
    if "instance_cos" in matched[0][0]:
        add("instance_cos", *totals("instance_cos"))
    return intervals
