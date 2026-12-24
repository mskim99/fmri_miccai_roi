"""NumPy diagnostics for a single subject in a fixed, externally verified UID order.

All correlations compare *between-object distances*, allowing layers of different
dimensions. The measurements are descriptive. Object pairs share endpoints, so
ordinary independent-sample correlation tests would be inappropriate here.
"""

from __future__ import annotations

import numpy as np


_ROI = (
    "roi_raw",
    "roi_cls",
    "roi_adapted",
    "roi_weights",
    "roi_profiles",
    "roi_content",
    "roi_profile_projected",
    "roi_conditioned",
    "roi_memory",
    "roi_detail",
    "roi_instance",
)
_POOLED = (
    "semantic_features",
    "spatial_features",
    "spatial_residual",
    "dino_patch_base",
    "detail_delta",
    "vit_patch_delta",
    "profile_patch_delta",
    "logits",
    "global_features",
    "patch_features",
    "dino_cls",
    "dino_patch",
)
_BANK = ("bank_nonzero", "bank_entropy", "bank_eff_k", "bank_max")


def _distances(x):
    """Euclidean distances in float64, reducing cancellation for large offsets."""
    z = x - x[:1]
    gram = z @ z.T
    norms = gram.diagonal()
    scale = norms[:, None] + norms[None, :]
    d2 = scale - 2 * gram
    # Identical rows can differ at machine precision after matrix multiplication.
    d2[d2 <= 64 * np.finfo(float).eps * scale] = 0
    np.fill_diagonal(d2, 0)
    return np.sqrt(d2)


def dino_reference(tokens, *, patch_grid=4):
    """Return reusable [N,N] distance matrices for DINO CLS and local structure.

    Stream per-UID [1374,1024] targets. Subtract each object's 37x37 patch mean
    per channel, then use the same adaptive pooling boundaries as the decoder
    diagnostics. This coarse spatial descriptor omits high-frequency detail.
    Register tokens are excluded. No test-derived class template is fitted.
    """
    if type(patch_grid) is not int or not 2 <= patch_grid <= 37:
        raise ValueError("patch_grid must be an integer from 2 to 37")
    g = patch_grid
    bins = [slice(i * 37 // g, ((i + 1) * 37 + g - 1) // g) for i in range(g)]
    cls, patch = [], []
    for item in tokens:
        item = np.asarray(item)
        if item.shape != (1374, 1024) or item.dtype.kind != "f" or not np.isfinite(item).all():
            raise ValueError("Expected finite floating DINO targets [1374,1024] in UID order")
        cls.append(item[0].astype(np.float64))
        pixels = item[5:].reshape(37, 37, 1024)
        mean = pixels.mean(axis=(0, 1), dtype=np.float64)
        cells = [
            pixels[i, j].mean(axis=(0, 1), dtype=np.float64) - mean for i in bins for j in bins
        ]
        patch.append(np.concatenate(cells))
    if len(cls) < 2:
        raise ValueError("Need at least two DINO targets")
    return {"cls": _distances(np.stack(cls)), "patch": _distances(np.stack(patch))}


def _centered(x):
    """A constant distance vector has no identifiable correlation."""
    if x.size < 2 or np.ptp(x) <= 1e-12 * np.max(np.abs(x)):
        return None
    return x - x.mean()


def _correlate(x, y):
    if x is None or y is None:
        return None
    return float(np.clip((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)), -1, 1))


def _rsa(x, y, groups):
    left, right = [], []
    for group in groups:
        a, b = _centered(x[group]), _centered(y[group])
        if a is not None and b is not None:
            left.append(a)
            right.append(b)
    within = _correlate(np.concatenate(left), np.concatenate(right)) if left else None
    return _correlate(_centered(x), _centered(y)), within, len(left)


def _bank_stats(w):
    # Preserve the per-ROI distribution over references even in the ALL row.
    w = w.reshape(-1, w.shape[-1])
    sums = w.sum(axis=1, keepdims=True)
    if (w < 0).any() or not np.allclose(sums, 1, atol=2e-3, rtol=0):
        raise ValueError("roi_weights must be probabilities over Bank references")
    w = w / sums
    log_w = np.log(w, where=w > 0, out=np.zeros_like(w))
    return {
        "bank_nonzero": float(np.count_nonzero(w, axis=1).mean()),
        "bank_entropy": float(-(w * log_w).sum(axis=1).mean()),
        "bank_eff_k": float((1 / np.square(w).sum(axis=1)).mean()),
        "bank_max": float(w.max(axis=1).mean()),
    }


def _summary(values, first, second, same, groups, counts, refs):
    n = len(values)
    x = values.reshape(n, -1)
    distances = _distances(x)[first, second]
    # Sum of squared deviations from a centroid is sum_{i<j} d(i,j)^2 / n.
    squared = np.square(distances)
    total = squared.sum() / n
    within = sum(squared[group].sum() / count for group, count in zip(groups, counts))
    frac = float(np.clip(within / total, 0, 1)) if total > 0 else None

    norms = np.linalg.norm(x, axis=1, keepdims=True)
    unit = np.divide(x, norms, where=norms > 0, out=np.zeros_like(x))
    valid = (norms[first, 0] > 0) & (norms[second, 0] > 0)
    cos = np.clip((unit @ unit.T)[first, second], -1, 1)

    def cosine(mask):
        selected = cos[valid & mask]
        return float(selected.mean()) if len(selected) else None

    out = {
        "n": n,
        "dim": x.shape[1],
        "rms": float(np.sqrt(np.square(x).mean())),
        "centered_rms": float(np.sqrt(total / x.size)),
        "between_frac": 1 - frac if frac is not None else None,
        "between_frac_null": (len(counts) - 1) / (n - 1) if frac is not None else None,
        "within_frac": frac,
        "cos_same": cosine(same),
        "cos_other": cosine(~same),
    }
    for name, target in refs.items():
        all_pairs, within_pairs, num_groups = _rsa(distances, target, groups)
        out[f"rsa_{name}"] = all_pairs
        out[f"rsa_{name}_within"] = within_pairs
        out[f"rsa_{name}_groups"] = num_groups
    return out


def patch_diagnostics(features, *, frozen):
    """Aggregate exact grid energies before spatial pooling can change their means."""
    result = {}
    for name in ("vit_patch_delta", "detail_delta", "profile_patch_delta"):
        energy = features.get(name + "_energy")
        if energy is not None:
            total, common = energy.mean(0, dtype=np.float64)
            result[name + "_rms"] = float(np.sqrt(total))
            result[name + "_common_ratio"] = float(common / total) if total else None
    if frozen:
        for key in ("base_global_max_abs", "base_patch_mean_max_abs"):
            result[key] = float(features[key].max())
    return result


def describe_layers(features, labels, gt, roi_names, *, subject=""):
    """Produce CSV-ready dictionaries for one subject, one row per layer and ROI.

    features contains one or more of the named V14 activations, in exactly
    the UID order used for labels and dino_reference. ALL concatenates all
    coordinates per UID, including spatial positions. Never pool across subjects.

    * centered_rms removes the grand mean per coordinate. between_frac and
      within_frac partition the total squared dispersion around that mean.
      The former has a finite-sample permutation expectation between_frac_null.
      Within-class variation includes noise and is not evidence of useful detail.
    * cos_same and cos_other compare distinct nonzero objects by category.
    * rsa_* is Pearson correlation over all upper-triangle Euclidean distances.
      For *_within, retain same-category pairs, subtract each category's mean
      distance separately for each representation and pool the residuals. This
      gives more weight to categories with larger spreads and more pairs.
      *_groups counts categories with variable distances in both spaces.
    * bank_* summarizes positive support, Shannon entropy (nats), inverse
      participation 1/sum(p^2) and maximum probability, averaged over UIDs
      and, for ALL, ROIs. These values describe match concentration only.

    None denotes undefined or inapplicable scores. No classifier is trained.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.size < 2 or labels.dtype.kind not in "iuUS":
        raise ValueError("Provide at least two integer or string category labels")
    n = labels.size
    roi_names = tuple(map(str, roi_names))
    if not roi_names or len(set(roi_names)) != len(roi_names) or "ALL" in roi_names:
        raise ValueError("Expected distinct ROI names, excluding ALL")
    first, second = np.triu_indices(n, 1)
    same = labels[first] == labels[second]
    classes, counts = np.unique(labels, return_counts=True)
    groups = [same & (labels[first] == c) for c in classes]
    refs = {}
    for name in ("cls", "patch"):
        target = np.asarray(gt[name])
        if target.shape != (n, n) or not np.isfinite(target).all():
            raise ValueError(f"Expected finite [{n},{n}] GT {name} distances in UID order")
        refs[name] = target[first, second]
    rows = []
    for layer in _ROI + _POOLED:
        if layer not in features:
            continue
        a = np.asarray(features[layer], dtype=np.float64)
        if a.ndim < 2 or a.shape[0] != n or not a.size or not np.isfinite(a).all():
            raise ValueError(f"Expected finite {layer} activations [{n},...]")
        views = [("ALL", a)]
        if layer in _ROI:
            if a.ndim != 3 or a.shape[1] != len(roi_names):
                raise ValueError(f"Expected {layer} [{n},{len(roi_names)},D]")
            views.extend((roi, a[:, i]) for i, roi in enumerate(roi_names))
        for roi, values in views:
            stats = _summary(values, first, second, same, groups, counts, refs)
            bank = _bank_stats(values) if layer == "roi_weights" else dict.fromkeys(_BANK)
            rows.append({"subject": str(subject), "layer": layer, "roi": roi, **stats, **bank})
    if not rows:
        raise ValueError("No recognized V14 activations")
    return rows
