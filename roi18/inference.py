"""Bounded-memory V18 inference for feature scoring and ROI interventions."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import torch

from preprocess import SYN
from .model import REGIONS

_STAGES = ("query", "profile", "direct", "retrieved", "fused")
_ARMS = (
    "direct_only",
    "bank_only",
    "no_roi",
    "shuffled_roi",
    "fixed_semantic",
    "oracle_category",
    *("drop_" + roi for roi in REGIONS),
)


def _controls(keys, seed, classes):
    """One deterministic within-synset donor cycle, shared across subjects."""
    synsets = [key.split("/")[0] for key in keys]
    order = SYN if classes == len(SYN) else sorted(set(synsets))
    if len(order) != classes or not set(synsets).issubset(SYN):
        raise ValueError("Diagnostic class order does not match V18 classifier")
    labels = np.asarray([order.index(syn) for syn in synsets], dtype=np.int64)
    donor = np.empty_like(labels)
    rng = np.random.default_rng(seed)
    for label in np.unique(labels):
        group = np.flatnonzero(labels == label)
        if len(group) < 2:
            raise ValueError(
                f"shuffled_roi needs at least two UIDs for {order[label]}. "
                "Use evaluate to score a split containing singleton categories."
            )
        cycle = rng.permutation(group)
        donor[cycle] = np.roll(cycle, 1)
    return labels, donor


def _mapped(folder, name, shape, dtype=np.float16):
    return np.lib.format.open_memmap(
        str(folder / (name + ".npy")), mode="w+", dtype=dtype, shape=shape
    )


def _tensor(values, device):
    # Frozen input caches are read-only mappings. Copy the current batch only.
    return torch.from_numpy(np.array(values, copy=True)).to(device=device)


def _decode(net, features, category, dest, batch):
    pred = net.decode(features, category).half().cpu().numpy()
    if not np.isfinite(pred).all():
        raise ValueError(
            f"Invalid FP16 DINO predictions for {dest.filename} at {batch}"
        )
    dest[batch] = pred


def _interventions(net, run, labels, donor, batch, device):
    """Apply interventions after the full path has finished, with no re-encoding."""
    stages, arms = run["stages"], run["arms"]
    category = _tensor(run["logits"][batch].argmax(1), device)
    fused = _tensor(stages["fused"][batch], device)
    for name in ("direct", "retrieved"):
        dest = arms["direct_only" if name == "direct" else "bank_only"]
        _decode(net, _tensor(stages[name][batch], device), category, dest, batch)
    _decode(net, torch.zeros_like(fused), category, arms["no_roi"], batch)
    # Move only the donor's ROI content. Keep the recipient classifier fixed.
    donor_features = _tensor(stages["fused"][donor[batch]], device)
    _decode(net, donor_features, category, arms["shuffled_roi"], batch)
    _decode(net, fused, None, arms["fixed_semantic"], batch)
    _decode(net, fused, _tensor(labels[batch], device), arms["oracle_category"], batch)
    for r, roi in enumerate(REGIONS):
        # Zero the ROI at the fused input to the decoder, before attention.
        masked = fused.clone()
        masked[:, r] = 0
        _decode(net, masked, category, arms["drop_" + roi], batch)


@torch.inference_mode()
def predictions(a, net, bank, full, local, keys: list[str], scratch: Path):
    """Return one NumPy run per subject. Keep scratch alive through metrics.score.

    The standard evaluation only sees the number of keys. No GT DINO features
    or GT geometry enter inference. Only the diagnostic oracle and shuffled
    control need category labels. The reference bank is the frozen fit split.
    """
    diagnose = a.command == "diagnose"
    n, subjects = len(keys), len(a.subjects)
    if min(n, subjects, a.batch_size) < 1:
        raise ValueError("Need subjects, keys and a positive inference batch size")
    if len(full) != subjects or len(local) != subjects or len(bank.keys) != subjects:
        raise ValueError("Subject count mismatch between cached inputs and V18 bank")
    if any(len(items) != n for items in [*full, *local]):
        raise ValueError("Input rows must match the requested split")
    if net.training:
        raise ValueError("Call net.eval() before inference")
    classes = bank.labels.shape[1]
    if diagnose:
        labels, donor = _controls(keys, a.seed, classes)
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    shape = (n, *net.mean_dino.shape)
    payload = 2 * net.mean_dino.numel() * n
    if diagnose:
        payload *= 1 + len(_ARMS)
        payload += 4 * n * len(REGIONS) * 8 * (4 * net.width + len(bank.labels))
    if shutil.disk_usage(scratch).free < subjects * payload:
        raise OSError(
            f"Need at least {subjects * payload / 2**30:.2f} GiB free under {scratch}"
        )
    eligible = torch.ones(len(bank.labels), dtype=torch.bool, device=a.device)
    batches = [
        slice(start, min(n, start + a.batch_size))
        for start in range(0, n, a.batch_size)
    ]
    runs = []
    for sid, subject in enumerate(a.subjects):
        print(f"[V18 inference] {subject} | {n} UIDs", flush=True)
        folder = scratch / f"subject_{sid}"
        folder.mkdir()
        run = dict(
            pred=_mapped(folder, "pred", shape),
            logits=np.empty((n, classes), dtype=np.float32),
        )
        if diagnose:
            # Use views on the frozen arrays, retaining tap order and block IDs.
            stages = {
                f"vit_{j + 1}_block_{level}": local[sid][:, :, j]
                for j, level in enumerate(a.layers)
            }
            run["stages"] = stages
        for batch in batches:
            indices = torch.full(
                (batch.stop - batch.start,), sid, dtype=torch.long, device=a.device
            )
            out = net.encode(
                _tensor(full[sid][batch], a.device),
                _tensor(local[sid][batch], a.device),
                indices,
                bank,
                eligible,
            )
            run["logits"][batch] = out["logits"].float().cpu().numpy()
            _decode(net, out["fused"], out["logits"].argmax(1), run["pred"], batch)
            if diagnose:
                for name in _STAGES:
                    if name not in stages:
                        stages[name] = _mapped(
                            folder, name, (n, *out[name].shape[1:]), np.float32
                        )
                    stages[name][batch] = out[name].float().cpu().numpy()
            del out
        run["pred"].flush()
        if diagnose:
            for name in _STAGES:
                stages[name].flush()
            run["arms"] = {name: _mapped(folder, name, shape) for name in _ARMS}
            for batch in batches:
                _interventions(net, run, labels, donor, batch, a.device)
            for mapped in run["arms"].values():
                mapped.flush()
        runs.append(run)
    return runs
