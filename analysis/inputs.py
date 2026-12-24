"""Read original experiment receipts and reproduce the feature evaluator's test cache."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocess import SYN, read_keys
from train.g33_feat import split_keys
from train.run_io import (
    DECODER_FORMAT,
    V145_VARIANTS,
    fingerprint,
    read_json,
    record_run,
    run_path,
)
from train.v4_predict import verify_predictions

NET = "dinov2_vitl14_reg"


def read_split(cfg, root, mode, subjects, dino):
    train, test = [read_keys(cfg.data, s) for s in ("train", "test")]
    if any(key.split("/")[0] not in SYN for key in train + test):
        raise ValueError("Unexpected category in train/test annotation")
    train_ids = [key.split("/")[1] for key in train]
    uids = [key.split("/")[1] for key in test]
    if set(train_ids).intersection(uids):
        raise ValueError("Overlapping train and test UIDs")
    meta = read_json(root / mode / "manifest.json")
    bank = read_json(root / "roi_bank" / "manifest.json")
    if (
        meta["format"] != DECODER_FORMAT
        or meta["variant"] != mode
        or not set(subjects) <= set(meta["subjects"]) <= set(bank["subjects"])
    ):
        raise ValueError(f"Wrong experiment or subject selection at {root}/{mode}")
    if mode in V145_VARIANTS and "variant" not in bank and meta["hold"]:
        # Previously saved V14-5 runs used one random split over sorted bare UIDs.
        ids = sorted(train_ids)
        count = min(len(ids) - 1, max(1, round(len(ids) * meta["hold"])))
        held = set(np.random.default_rng(0).permutation(ids)[:count].tolist())
        fit, val = [uid for uid in ids if uid not in held], sorted(held)
    else:
        fit, val = split_keys(train, meta["hold"])
    if meta.get("labels_sha256"):
        by_uid = {k.split("/")[1]: SYN.index(k.split("/")[0]) for k in train}
        ordered_labels = np.asarray([by_uid[u] for u in fit + val], dtype=np.int64)
        if hashlib.sha256(ordered_labels).hexdigest() != meta["labels_sha256"]:
            raise ValueError("Train/validation class labels differ from training manifest")
    selected = set(fit)
    refs = [k for k in train if k.split("/")[1] in selected]
    if bank["refs"] != refs or bank["hold"] != meta["hold"]:
        raise ValueError(
            "G33 reference list differs from decoder split. Check --config and --root."
        )
    val_path = root / mode / "val_uids.json"
    if val_path.is_file() and val != read_json(val_path):
        raise ValueError(f"Validation UIDs differ from {val_path}")
    if dino is not None:
        print(
            f"[FIT] {len(fit)} fit, {len(val)} held out. Verifying training DINO hash | {dino}",
            flush=True,
        )
        # V4 includes validation files in its provenance hash but never in the fitted means.
        if fingerprint([dino / f"{u}.npy" for u in fit + val]) != meta["dino"]:
            raise ValueError(
                f"Training DINO files differ from {root}/{mode}/manifest.json. Check --dino."
            )
    return refs, val, test, uids, meta, bank


def read_export(root, mode, step, sub, uids, meta, bank):
    folder = run_path(root, sub, mode, step) / "pred"
    if not (folder / "ready.json").is_file():
        raise FileNotFoundError(
            f"Incomplete export at {folder}. Check --root/--mode/--steps/--subs, "
            "or run only v4-predict on this checkpoint without --limit or --drop-roi."
        )
    weights = root / mode / f"decoder_{step}.pt"
    version = verify_export(folder, weights, uids, mode, step, sub, None)
    export = read_json(folder / "manifest.json")
    if (
        version != meta["format"]
        or export.get("bank") != meta["bank"]
        or export.get("subject_index") != bank["subjects"].index(sub)
    ):
        raise ValueError(f"Decoder version, Bank or subject index mismatch at {folder}")
    return folder, read_logits(folder / "analysis.npz", uids, mode), export


def read_logits(path, uids, mode):
    """Read aligned class scores from a complete export."""
    with np.load(path, allow_pickle=False) as data:
        if list(data["uids"]) != uids:
            raise ValueError(f"UID order mismatch at {path}")
        logits = data["logits"]
        if (
            list(data["classes"]) != SYN
            or logits.shape != (len(uids), len(SYN))
            or not np.isfinite(logits).all()
        ):
            raise ValueError(f"Invalid classes or logits at {path}")
    return logits


def reference_dir(args, cfg, keys, predictions):
    """Create only evaluation references. User-provided targets are strictly read-only."""
    uids = [k.split("/")[1] for k in keys]
    c = cfg.config
    view, thr = int(c.preprocessing.view), int(c.preprocessing.thr)
    if not 0 <= view < 6 or not 1 <= thr <= 255:
        raise ValueError("Check preprocessing.view and preprocessing.thr")
    if args.gt_dino is not None:
        folder = args.gt_dino.expanduser().resolve()
        if any(folder == (pred / "tokens").resolve() for pred in predictions):
            raise ValueError("A prediction directory cannot be the reference.")
        missing = [u for u in uids if not (folder / f"{u}.npy").is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} TEST references missing in {folder}, first {missing[0]}. "
                "Omit --gt-dino to build the test cache from stimulus frames."
            )
        meta = folder / "manifest.json"
        if meta.is_file():
            info = read_json(meta)
            if info.get("format") == "roi-prism-test-dino-v1" and (
                info.get("keys") != keys
                or info.get("view") != view
                or info.get("threshold") != thr
                or info.get("encoder") != NET
            ):
                raise ValueError(
                    "Test reference metadata differs from annotations or preprocessing"
                )
        print("[GT] Using supplied test features. Verify their view, encoder and preprocessing.")
        return folder

    frames = (
        Path(args.frames or c.paths.gt_views or Path(c.paths.targets) / "frames")
        .expanduser()
        .resolve()
    )
    files = [frames / u / f"{view}.png" for u in uids]
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} stimulus images, first {missing[0]}. "
            "Set --frames to the stimulus frame root or supply --gt-dino."
        )
    recipe = dict(
        format="roi-prism-test-dino-v1",
        encoder=NET,
        keys=keys,
        view=view,
        threshold=thr,
        images=fingerprint(files),
    )
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]
    base = args.cache_dir or Path(c.paths.targets) / "dino_eval_test"
    folder = base.expanduser().resolve() / digest
    record_run(folder, recipe)
    missing = [u for u in uids if not (folder / f"{u}.npy").is_file()]
    print(f"[GT] view={view} cached={len(uids) - len(missing)}/{len(uids)} | {folder}", flush=True)
    if missing:
        from inference import run_dinov2

        device = args.device or f"cuda:{args.gpu}"
        with TemporaryDirectory() as tmp:
            names = Path(tmp) / "test_uids.txt"
            names.write_text("\n".join(missing) + "\n", encoding="utf-8")
            run_dinov2(
                argparse.Namespace(
                    frames=frames,
                    uid_list=names,
                    limit=0,
                    view=view,
                    thr=thr,
                    device=device,
                    out=folder,
                )
            )
    return folder


def verify_export(folder, weights, uids, mode, step, sub, drop_roi):
    """Validate run identity and all file hashes before scoring."""
    meta = read_json(folder / "manifest.json")
    expected = dict(subject=sub, v4_mode=mode, step=step, run=folder.parent.name, uids=uids)
    if (
        any(meta.get(key) != value for key, value in expected.items())
        or meta.get("drop_roi") != drop_roi
    ):
        raise ValueError(f"Subject, mode, step, ROI or UID mismatch at {folder}")
    verify_predictions(folder, weights, uids)
    return meta["decoder_format"]


def retrieval(pred_cls, gt_cls, classes):
    """Paired cosine and predicted-to-reference identification, with ties."""

    def normalize(x):
        x = np.asarray(x, dtype=np.float64)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        if (norm == 0).any() or not np.isfinite(norm).all():
            raise ValueError("Invalid or zero CLS vector")
        return x / norm

    similarity = normalize(pred_cls) @ normalize(gt_cls).T
    same = classes[:, None] == classes[None, :]

    def hits(scores):
        tied = scores == scores.max(axis=1, keepdims=True)
        return np.diag(tied).astype(float) / tied.sum(axis=1)

    within = hits(np.where(same, similarity, -np.inf))
    within[same.sum(axis=1) < 2] = np.nan
    return np.diag(similarity).clip(-1, 1), hits(similarity), within
