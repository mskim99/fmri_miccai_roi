#!/usr/bin/env python3
"""Replay a V14 decoder on its original validation UIDs only.

Use a run trained with a nonzero --hold. Reads the train/test UID lists to
check disjointness. Uses only the original training DINO files and train-side
G33 cache, with no test predictions, stimulus extraction or mesh generation.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import prism
from analysis.category_baseline import build_means
from analysis.extract_roi import Extractor
from analysis.inputs import read_split
from diagnose_prism import category_report
from preprocess import SYN, is_component, read_keys
from train.g33_feat import TOKEN_SHAPE
from train.run_io import (
    GROUP_VARIANTS,
    CLS_VARIANTS,
    PATCH_VARIANTS,
    V148_VARIANTS,
    VARIANTS,
    fingerprint,
    read_json,
    write_report,
)


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, default=prism.DEFAULT)
    p.add_argument("--mode", choices=VARIANTS)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument(
        "--root", type=Path, help="Training output root containing <mode>/ and roi_bank/"
    )
    p.add_argument("--dino", type=Path, help="Read-only training DINO directory")
    p.add_argument("--subs", help="Comma-separated subset of the trained subjects")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", help="cpu, cuda or cuda:1")
    p.add_argument("--batch-size", type=int, default=6)
    a = p.parse_args(argv)
    if a.steps < 1 or a.gpu < 0 or a.batch_size < 1:
        p.error("Choose positive steps and batch size, and a nonnegative GPU index.")
    if a.device in (None, "cuda"):
        a.device = f"cuda:{a.gpu}"
    return a


def _verify(ex, meta, refs, val):
    from train.g33_bank import load_details, load_queries

    if (
        ex.refs != refs
        or ex.classes != SYN
        or ex.subjects != meta["subjects"]
        or ex.network != meta["network"]
        or ex.digest != meta["bank"]
        or hashlib.sha256(ex.text.cpu().contiguous().numpy()).hexdigest() != meta["text_sha256"]
    ):
        raise ValueError("Checkpoint and training manifest disagree")
    # Training hashed the full subject-major array. Verify all subjects even
    # for a subset report, streaming one subject at a time.
    checks = [("val_queries", load_queries)]
    if ex.mode in GROUP_VARIANTS:
        checks.append(("val_details", load_details))
    if ex.mode in CLS_VARIANTS:
        from train.g33_bank import load_roi_cls

        checks.append(("val_roi_cls", load_roi_cls))
    if ex.mode in PATCH_VARIANTS:
        from train.g33_bank import load_roi_patches

        checks.append(("val_roi_patches", load_roi_patches))
    for field, load in checks:
        digest = hashlib.sha256()
        for sub in ex.subjects:
            rows = load(ex.root / sub / "g33", sub, ex.state, ex.digest, "train", val)
            digest.update(np.ascontiguousarray(rows))
        if digest.hexdigest() != meta.get(field):
            raise ValueError(f"Validation cache differs from training manifest ({field})")


def _predict(ex, subject, uids, folder):
    token_dir = folder / "tokens"
    token_dir.mkdir(parents=True)
    logits, spatial = [], []
    start = 0
    for batch in ex.iter_features(subject, uids, split="train"):
        tokens = batch["tokens"].astype(np.float16)
        stop = start + len(tokens)
        if (
            stop > len(uids)
            or tokens.shape[1:] != TOKEN_SHAPE
            or not np.isfinite(tokens).all()
            or batch["logits"].shape != (len(tokens), len(SYN))
        ):
            raise ValueError(f"Invalid held-out predictions for {subject}")
        for uid, token in zip(uids[start:stop], tokens):
            np.save(token_dir / f"{uid}.npy", token, allow_pickle=False)
        logits.append(batch["logits"])
        if ex.mode in V148_VARIANTS:
            spatial.append(batch["spatial_residual"])
        start = stop
    if start != len(uids):
        raise ValueError(f"Incomplete held-out predictions for {subject}")
    return folder, np.concatenate(logits), np.concatenate(spatial) if spatial else None


def main(argv=None):
    a = options(argv)
    cfg = prism.Settings(a.config)
    a.mode = a.mode or cfg.config.method_cd.variant
    root = (a.root or cfg.output_root(a.mode)).expanduser().resolve()
    original = read_json(root / a.mode / "manifest.json")
    if not original.get("hold"):
        raise ValueError(
            "No held-out UIDs in this run. Use a separate run trained with --hold 0.08."
        )
    subjects = original["subjects"] if a.subs is None else [s.strip() for s in a.subs.split(",")]
    for names in (subjects, original["subjects"]):
        if (
            not names
            or len(set(names)) != len(names)
            or "MEAN" in names
            or not all(map(is_component, names))
        ):
            raise ValueError("Expected distinct valid subject names")
    dino = a.dino or prism.optional_path(cfg.config.g33.dino)
    if dino is None:
        raise ValueError("Supply --dino pointing to the original training targets.")
    dino = dino.expanduser().resolve()
    refs, val, _, _, meta, _ = read_split(cfg, root, a.mode, subjects, dino)
    if not val or val != read_json(root / a.mode / "val_uids.json"):
        raise ValueError("Missing or inconsistent held-out UID list")
    by_uid = {k.split("/")[1]: k for k in read_keys(cfg.data, "train")}
    keys = [by_uid[uid] for uid in val]
    ex = Extractor(root, a.steps, device=a.device, batch_size=a.batch_size, mode=a.mode)
    _verify(ex, meta, refs, val)

    report = root / "validation" / f"{a.mode}_step_{a.steps}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    report.mkdir(parents=True, exist_ok=False)
    print(f"[VALIDATION] {len(val)} held-out UIDs | {subjects} | {report}", flush=True)
    info = dict(
        status="incomplete",
        version=1,
        split="validation",
        config=cfg.source,
        root=root,
        options=vars(a),
        subjects=subjects,
        fit_keys=refs,
        val_uids=val,
        val_keys=keys,
        hold=meta["hold"],
        train_dino=dino,
        training_dino_hash=meta["dino"],
        bank_hash=ex.digest,
        decoder_hash=fingerprint([ex.weights]),
    )
    write_report(report / "protocol.json", info)
    with TemporaryDirectory(dir=report) as tmp:
        exports = {s: _predict(ex, s, val, Path(tmp) / s) for s in subjects}
        means = build_means(refs, dino, val)
        info["template_counts"] = means.counts
        category_report(report, exports, dino, means, keys)
        if a.mode in V148_VARIANTS:
            from analysis.spatial_alignment import score_spatial, spatial_reference
            from diagnose_prism import write_spatial_report

            reference = spatial_reference(means, keys, dino)
            rows = []
            for sub, (_, _, predicted) in exports.items():
                rows.extend(score_spatial(sub, keys, predicted, reference))
            write_spatial_report(report, rows)
    info["status"] = "complete"
    write_report(report / "protocol.json", info)
    print(f"[OK] {report}", flush=True)
    return report


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        raise SystemExit(1)
