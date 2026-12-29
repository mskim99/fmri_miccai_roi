"""Matched, within-synset statistics. Only small vectors of pairs are kept.

Adapted from the pre-S1 controls. A resampling unit is a whole synset, with
its subjects, UIDs and pair identities kept together. Intervals describe
category variability for the observed subjects, not unseen-subject uncertainty.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np


def interval_estimator(draws, seed):
    if draws < 1 or seed < 0:
        raise ValueError("Need positive bootstrap draws and a nonnegative seed")
    weights = {}

    def describe(values):
        good = np.asarray(values, dtype=np.float64)
        good = good[np.isfinite(good)]
        n = len(good)
        estimate = float(good.mean()) if n else None
        if n < 2:
            return estimate, n, None, None
        if n not in weights:
            idx = np.random.default_rng(seed).integers(n, size=(draws, n))
            w = np.zeros((draws, n), dtype=np.float64)
            np.add.at(w, (np.arange(draws)[:, None], idx), 1 / n)
            weights[n] = w
        sample = np.einsum("ij,j->i", weights[n], good)
        lo, hi = np.quantile(sample, [0.025, 0.975])
        return estimate, n, float(lo), float(hi)

    return describe


def _rank(x):
    """Unit length centered midranks. A constant RDM has no defined rho."""
    v = np.asarray(x, dtype=np.float64)
    if v.ndim != 1 or not np.isfinite(v).all():
        raise ValueError("Expected a finite vector of within-category distances")
    _, idx, counts = np.unique(v, return_inverse=True, return_counts=True)
    if len(counts) < 2:
        return np.full(v.shape, np.nan)
    r = (np.cumsum(counts) - counts / 2)[idx.reshape(-1)] - v.size / 2
    return r / np.linalg.norm(r)


def _pool(matrix):
    count = np.isfinite(matrix).sum(0)
    out = np.full(count.shape, np.nan)
    np.divide(np.nansum(matrix, axis=0), count, out=out, where=count > 0)
    return out, count


def rsa(panel, refs, subjects, synsets, transitions, describe):
    """panel[(stage, roi)][category] contains one pair vector per subject.

    Ragged categories are supported. Compute rho before pooling subjects,
    then use equal category weights. For changes, subtract matched estimates
    within subject and category first. Undefined correlations stay missing.
    """
    estimates = {}
    ns, nc = len(subjects), len(synsets)
    pairs = list(combinations(range(ns), 2))
    targets = {name: [_rank(v) for v in groups] for name, groups in refs.items()}
    for key, groups in panel.items():
        fit = {name: np.empty((ns, nc)) for name in refs}
        cross = np.empty((len(pairs), nc))
        for c, block in enumerate(groups):
            r = np.stack([_rank(values) for values in block])
            if not r.shape[1]:
                for matrix in fit.values():
                    matrix[:, c] = np.nan
                cross[:, c] = np.nan
                continue
            for name, reference in targets.items():
                fit[name][:, c] = np.clip(r @ reference[c], -1, 1)
            cross[:, c] = np.clip([r[i] @ r[j] for i, j in pairs], -1, 1)
        estimates[key] = fit, cross

    summary, categories, changes = [], [], []

    def emit(key, previous=None):
        stage, roi = key
        fit, cross = estimates[key]
        if previous is None:
            identity = dict(stage=stage, roi=roi)
            prefix = ""
        else:
            identity = dict(before=previous[0], after=stage, roi=roi)
            prefix = "delta_"
            prior, x0 = estimates[previous]
            fit = {name: v - prior[name] for name, v in fit.items()}
            cross = cross - x0
        xm, xn = _pool(cross)
        cross_ci = describe(xm)
        for ref, values in fit.items():
            for sid, sub in enumerate([*subjects, "MEAN"]):
                pooled = sid == ns
                block = values if pooled else values[sid : sid + 1]
                means, counts = _pool(block)
                rho, n, lo, hi = describe(means)
                x, nx, xl, xh = cross_ci if pooled else (None, 0, None, None)
                base = dict(**identity, subject=sub, reference=ref)
                row = dict(
                    **base,
                    n_categories=n,
                    n_blocks=int(counts.sum()),
                    total_blocks=block.size,
                    low95=lo,
                    high95=hi,
                    cross_n_categories=nx,
                    n_cross_blocks=int(xn.sum()) if pooled else 0,
                    total_cross_blocks=cross.size if pooled else 0,
                    cross_low95=xl,
                    cross_high95=xh,
                )
                row[prefix + "rho"] = rho
                row[prefix + "cross_subject_rho"] = x
                if previous is not None:
                    changes.append(row)
                    continue
                summary.append(row)
                for j, syn in enumerate(synsets):
                    categories.append(
                        dict(
                            **base,
                            synset=syn,
                            rho=means[j],
                            cross_subject_rho=xm[j] if pooled else None,
                            n_blocks=int(counts[j]),
                            total_blocks=len(block),
                            n_cross_blocks=int(xn[j]) if pooled else 0,
                            total_cross_blocks=len(cross) if pooled else 0,
                        )
                    )

    for key in panel:
        emit(key)
    for before, after in transitions:
        for stage, roi in panel:
            if stage == after and (before, roi) in panel:
                emit((stage, roi), (before, roi))
    return summary, categories, changes
