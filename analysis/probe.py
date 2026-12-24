"""Optional train-only nearest-centroid probes for each traced representation."""

from __future__ import annotations

import numpy as np

from preprocess import SYN
from train.roi_masks import ROI_NAMES


def score_centroids(x, centers, labels):
    """Uniform credit for ties, including constant representations."""
    x = np.asarray(x, dtype=np.float64).reshape(len(labels), -1)
    c = np.asarray(centers, dtype=np.float64).reshape(len(centers), -1)
    scores = np.empty((len(x), len(c)), dtype=np.float64)
    for j, center in enumerate(c):
        delta = x - center
        scores[:, j] = np.einsum("ij,ij->i", delta, delta)
    tied = scores == scores.min(axis=1, keepdims=True)
    hits = tied[np.arange(len(x)), labels] / tied.sum(axis=1)
    return float(hits.mean())


def probe(extractor, sub, fit_keys, test_keys, features, layer_rows):
    """Use the exact fitted bank split. Only 13 sums per layer remain resident."""
    fit = [key.split("/")[1] for key in fit_keys]
    ids = np.array([SYN.index(key.split("/")[0]) for key in fit_keys])
    labels = np.array([SYN.index(key.split("/")[0]) for key in test_keys])
    if set(fit).intersection(k.split("/")[1] for k in test_keys):
        raise ValueError("Test leakage into centroid probe")
    counts = np.bincount(ids, minlength=len(SYN))
    if not counts.all():
        raise ValueError("Centroid probe needs at least one training example in every class")
    centers = {
        name: np.zeros((len(SYN), *arr.shape[1:]), np.float64) for name, arr in features.items()
    }
    offset = 0
    for k, batch in enumerate(extractor.iter_features(sub, fit, split="train")):
        n = len(batch["roi_raw"])
        for name, table in centers.items():
            x = batch[name]
            for j, label in enumerate(ids[offset : offset + n]):
                table[label] += x[j]
        offset += n
        if k % 20 == 0 or offset == len(fit):
            print(f"[PROBE] {sub} | {offset}/{len(fit)} train objects", flush=True)
    if offset != len(fit):
        raise ValueError("Incomplete probe training stream")
    for table in centers.values():
        table.reshape(len(SYN), -1)[:] /= counts[:, None]
    for row in layer_rows:
        name, roi = row["layer"], row["roi"]
        x, c = features[name], centers[name]
        if roi != "ALL":
            idx = ROI_NAMES.index(roi)
            x, c = x[:, idx], c[:, idx]
        row["centroid_top1"] = score_centroids(x, c, labels)
        row["centroid_chance"] = 1 / len(SYN)
