"""Frozen G33 reference bank and split-specific ROI query descriptors."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import torch

from preprocess import FRAMES, is_component, read_keys
from train.g33_encoder import encode_batches, mask_for_subject
from train.g33_feat import _save_token, split_for_v4
from train.roi_masks import N_ROIS, ROI_NAMES, P
from train.run_io import (
    fingerprint,
    log_line,
    read_json,
    record_run,
    save_torch,
    write_report,
)


def _write_receipt(path, contents):
    write_report(path, contents)
    if read_json(path) != contents:
        raise OSError(f"Could not verify G33 cache receipt at {path}")


def _scan_revisions(root, subject, keys):
    """Catch changes without re-reading every full-resolution scan for a second time."""
    digest = hashlib.sha256()
    for key in keys:
        path = root / subject / "npy_data" / f"{key}.npy"
        stat = path.stat()
        digest.update(f"{key} {stat.st_size} {stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def _bank_inputs(args, refs):
    from omegaconf import OmegaConf

    source = args.atlas_dir or args.roi_masks
    if not source or (args.atlas_dir and args.roi_masks):
        raise ValueError("G33 needs aligned atlas priors or fitted ROI masks.")
    config = args.encoder_config
    if OmegaConf.is_config(config):
        config = OmegaConf.to_container(config, resolve=True)
    for subject in args.peers:
        mask = source / f"{subject}.npz"
        if not mask.is_file():
            raise FileNotFoundError(
                f"Missing G33 aligned ROI input for {subject}: {mask}. "
                "Set --atlas-dir or --roi-masks to the subject .npz directory."
            )
    encoders = {}
    inputs = {}
    for subject in args.peers:
        path = args.encoders[subject].resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing pretrained fMRI ViT for {subject}: {path}. Set --g33-encoder."
            )
        if path not in encoders:
            log_line(f"[G33 BANK] 동결 ViT 확인 | {path}")
            encoders[path] = fingerprint([path])
        inputs[subject] = {
            "encoder": encoders[path],
            "roi_input": fingerprint([source / f"{subject}.npz"]),
            "scans": _scan_revisions(args.data_root, subject, refs),
        }
    return {
        "format": "g33-roi-v1",
        "subjects": list(args.peers),
        "refs": refs,
        "roi_names": list(ROI_NAMES),
        "frames": list(FRAMES),
        "hold": args.hold,
        "data_root": str(args.data_root.resolve()),
        "encoder_config": config,
        "mask_source": "atlas" if args.atlas_dir else "prefit",
        "tau": args.tau if args.atlas_dir else None,
        "inputs": inputs,
    }


def _normalized(rows):
    return (
        rows.dtype == torch.float32
        and torch.isfinite(rows).all()
        and (rows.mean(-1).abs() < 1e-5).all()
        and ((rows.norm(dim=-1) - 1).abs() < 1e-5).all()
    )


def _encode(args, subject, mask, keys):
    done = 0
    for batch, rows in encode_batches(args, subject, args.encoders[subject], mask, keys):
        if (
            not batch
            or list(batch) != keys[done : done + len(batch)]
            or rows.ndim != 3
            or rows.shape[:2] != (len(batch), N_ROIS)
            or rows.size(2) < 2
            or not _normalized(rows)
        ):
            raise ValueError(f"Invalid G33 descriptors or key order for {subject}")
        done += len(batch)
        yield batch, rows.float().cpu()
    if done != len(keys):
        raise ValueError(f"Incomplete G33 scans for {subject}: {done}/{len(keys)}")


def _open_bank(path, peers, refs):
    state = torch.load(path, map_location="cpu", weights_only=True)
    s, k = len(peers), len(refs)
    bank = state["bank_h"]
    masks = state["roi_masks"]
    if (
        state["subjects"] != list(peers)
        or state["refs"] != refs
        or state["roi_names"] != list(ROI_NAMES)
        or bank.ndim != 4
        or bank.shape[:3] != (s, k, N_ROIS)
        or bank.size(-1) < 2
        or not _normalized(bank)
        or masks.shape != (s, N_ROIS, P)
        or not torch.isfinite(masks).all()
        or (masks < 0).any()
        or (masks.sum(-1) <= 0).any()
        or (masks.sum(1) > 1.00001).any()
        or state["bank_ok"].shape != (s, k)
        or state["bank_ok"].dtype != torch.bool
        or not state["bank_ok"].all()
    ):
        raise ValueError(f"Invalid cached G33 bank: {path}")
    return state


def load_bank(args):
    """Verify the immutable bank without opening scans, images or encoder weights."""
    return _read_bank(args.out / "roi_bank", args.subs)


def _read_bank(root, subjects):
    path = root / "bank.pt"
    meta = read_json(root / "manifest.json")
    digest = fingerprint([path])
    if (
        meta.get("format") != "g33-roi-v1"
        or digest != read_json(root / "ready.json").get("bank")
        or not set(subjects) <= set(meta["subjects"])
    ):
        raise ValueError(f"Inconsistent G33 bank or subject selection at {root}")
    return _open_bank(path, meta["subjects"], meta["refs"]), digest


def _import_bank(src, dest, inputs):
    """Copy a verified frozen bank. Never write into its original run."""
    if src.resolve() == dest.resolve():
        raise ValueError(
            "Set --reuse-bank to the original roi_bank folder and --out to a new root."
        )
    if (dest / "ready.json").is_file():
        return
    manifest = read_json(src / "manifest.json")
    if manifest != json.loads(json.dumps(inputs, default=str)):
        changed = [k for k in inputs if inputs[k] != manifest.get(k)]
        raise ValueError(
            f"Existing Bank inputs differ ({changed}). Check the data, mask, subjects and --hold or omit --reuse-bank."
        )
    receipt = read_json(src / "ready.json")
    with TemporaryDirectory(dir=dest, prefix=".bank-") as tmp:
        staged = Path(tmp) / "bank.pt"
        copyfile(src / "bank.pt", staged)
        if receipt.get("bank") != fingerprint([staged]):
            raise ValueError(f"Invalid source Bank checksum in {src}")
        _open_bank(staged, inputs["subjects"], inputs["refs"])
        staged.replace(dest / "bank.pt")
    _write_receipt(dest / "ready.json", receipt)
    log_line(f"[G33 BANK] 기존 Bank 검증 및 복사 완료 | {src} → {dest}")


def _bank(args, refs):
    """Publish one immutable snapshot before opening any held-out or test scan."""
    path = args.bank_dir / "bank.pt"
    receipt = args.bank_dir / "ready.json"
    s, k = len(args.peers), len(refs)
    log_line(f"[G33 BANK] 참조 확인 | 피험자 {s}명 | ROI {N_ROIS}개 | 학습 객체 {k}개")
    inputs = _bank_inputs(args, refs)
    record_run(args.bank_dir, inputs)
    if getattr(args, "reuse_bank", None):
        _import_bank(args.reuse_bank, args.bank_dir, inputs)
    if path.is_file() and receipt.is_file():
        digest = fingerprint([path])
        if read_json(receipt)["bank"] != digest:
            raise ValueError(f"G33 Bank fingerprint mismatch in {path}. Choose a fresh --out.")
        state = _open_bank(path, args.peers, refs)
        log_line(f"[G33 BANK] 고정 Bank 재사용 | {path}")
        return state, digest

    masks, bank = [], None
    for i, subject in enumerate(args.peers):
        log_line(f"[G33 BANK] 피험자 {i + 1}/{s} | {subject} | Soft ROI mask 준비")
        mask = mask_for_subject(args, subject, refs)
        masks.append(mask)
        n = 0
        for j, (batch, rows) in enumerate(_encode(args, subject, mask, refs), 1):
            if bank is None:
                bank = torch.empty(s, k, N_ROIS, rows.size(2), dtype=torch.float32)
            if rows.size(2) != bank.size(3):
                raise ValueError("G33 encoder widths must match across subjects")
            bank[i, n : n + len(batch)] = rows
            n += len(batch)
            if j == 1 or j % args.log_every == 0 or n == k:
                done = i * k + n
                log_line(
                    f"[G33 BANK] {subject} {n}/{k} | 전체 {done}/{s * k} ({done / (s * k):.1%})"
                )
    state = {
        "subjects": list(args.peers),
        "refs": refs,
        "roi_names": list(ROI_NAMES),
        "roi_masks": torch.stack(masks),
        "bank_h": bank,
        "bank_ok": torch.ones(s, k, dtype=torch.bool),
    }
    save_torch(state, path)
    saved = _open_bank(path, args.peers, refs)
    if any(not torch.equal(saved[k], state[k]) for k in ("bank_h", "roi_masks", "bank_ok")):
        raise OSError(f"G33 Bank write verification failed for {path}")
    del saved
    digest = fingerprint([path])
    _write_receipt(receipt, {"bank": digest})
    log_line(f"[G33 BANK] 저장 완료 | {tuple(bank.shape)} | {path}")
    return state, digest


def _read_query(path, width, checksum):
    """Return a verified row or None so G33 can rebuild one damaged file."""
    if checksum:
        try:
            data = np.load(path, allow_pickle=False)
            if (
                isinstance(data, np.ndarray)
                and data.dtype == np.float32
                and data.shape == (N_ROIS, width)
                and np.isfinite(data).all()
                and hashlib.sha256(data).hexdigest() == checksum
            ):
                return data
        except (OSError, ValueError, EOFError, BadZipFile, BufferError):
            pass
    return None


def _query_receipt(folder, subject, digest):
    info = read_json(folder / "ready.json")
    if (
        info.get("subject") != subject
        or info.get("bank") != digest
        or not isinstance(info.get("queries"), dict)
    ):
        raise ValueError(f"Incompatible G33 query cache in {folder}")
    return info["queries"]


def load_queries(root, subject, state, digest, split, uids):
    """Shared validation and ordered reads for held-out and test queries."""
    meta = read_json(root / "manifest.json")
    if (
        meta["subject"] != subject
        or meta["bank"] != digest
        or meta["refs"] != state["refs"]
        or meta["peers"] != state["subjects"]
        or meta["roi_names"] != list(ROI_NAMES)
    ):
        raise ValueError(f"G33 {split} inputs do not match the decoder bank at {root}")
    folder = root / split
    hashes = _query_receipt(folder, subject, digest)
    width = state["bank_h"].size(-1)
    rows = np.empty((len(uids), N_ROIS, width), dtype=np.float32)
    for i, uid in enumerate(uids):
        path = folder / "queries" / f"{uid}.npy"
        row = _read_query(path, width, hashes.get(uid))
        if row is None:
            raise ValueError(f"Invalid G33 {split} query at {path}. Run g33 --resume.")
        rows[i] = row
    return rows


def _queries(args, subject, splits, state, digest):
    root = args.out / subject / "g33"
    refs, peers = state["refs"], state["subjects"]
    # This manifest is deliberately independent of the test split. A training-only
    # cache can later be extended to test scans without invalidating its bank.
    record_run(
        root,
        {
            "format": "g33-queries-v1",
            "subject": subject,
            "source": "roi",
            "hold": args.hold,
            "refs": refs,
            "peers": peers,
            "bank": digest,
            "roi_names": list(ROI_NAMES),
            "width": state["bank_h"].size(-1),
        },
    )
    sid = peers.index(subject)
    bank = state["bank_h"][sid]
    columns = {key: i for i, key in enumerate(refs)}
    pending, unseen, seen = {}, [], []
    checksums, previous = {}, {}
    for split, keys in splits.items():
        folder = root / split
        record_run(
            folder,
            {
                "subject": subject,
                "bank": digest,
                "annotation": fingerprint([args.data_root / f"annotations/core_{split}_list.txt"]),
                "scans": _scan_revisions(args.data_root, subject, keys),
            },
        )
        queries = folder / "queries"
        queries.mkdir(parents=True, exist_ok=True)
        stale = {p.stem for p in queries.glob("*.npy")} - {k.split("/")[1] for k in keys}
        if stale:
            raise ValueError(f"Unexpected G33 UID in {queries}: {min(stale)}")
        receipt = folder / "ready.json"
        cached = (
            _query_receipt(folder, subject, digest) if args.resume and receipt.is_file() else {}
        )
        imported = {}
        source = getattr(args, "reuse_v12", None)
        if source and any(key not in columns for key in keys):
            source = source / subject / "g33" / split
            if (source / "ready.json").is_file():
                if read_json(source / "manifest.json") != read_json(folder / "manifest.json"):
                    raise ValueError(
                        f"Changed annotations or scans in {source}. Use --reuse-bank to recompute queries."
                    )
                imported = _query_receipt(source, subject, digest)
        previous[split] = cached
        checksums[split] = {}
        for key in keys:
            uid = key.split("/")[1]
            path = queries / f"{uid}.npy"
            # References can be verified (and restored) directly from the fixed bank.
            checksum = (
                hashlib.sha256(bank[columns[key]].numpy().tobytes()).hexdigest()
                if key in columns
                else cached.get(uid)
            )
            if args.resume and _read_query(path, bank.size(-1), checksum) is not None:
                checksums[split][uid] = checksum
                continue
            if key not in columns and uid in imported:
                row = _read_query(source / "queries" / path.name, bank.size(-1), imported[uid])
                if row is not None:
                    _save_token(path, row)
                    checksums[split][uid] = imported[uid]
                    continue
            pending[key] = (split, path)
            (seen if key in columns else unseen).append(key)
        if any(key in pending for key in keys):
            receipt.unlink(missing_ok=True)
    total = len(pending)
    log_line(
        f"[G33 ROI] {subject} | 쿼리 저장 대상 {total}개 | 재사용 {sum(map(len, splits.values())) - total}개"
    )

    def batches():
        for start in range(0, len(seen), args.bs):
            batch = seen[start : start + args.bs]
            yield batch, bank[[columns[key] for key in batch]]
        # Only held-out and test queries need an extra pass through the frozen ViT.
        if unseen:
            yield from _encode(args, subject, state["roi_masks"][sid], unseen)

    for i, (batch, rows) in enumerate(batches(), 1):
        if rows.size(-1) != bank.size(-1):
            raise ValueError(f"G33 query width differs from bank for {subject}")
        for key, row in zip(batch, rows.numpy()):
            split, path = pending.pop(key)
            _save_token(path, row)
            checksum = hashlib.sha256(row.tobytes()).hexdigest()
            if _read_query(path, bank.size(-1), checksum) is None:
                raise OSError(f"G33 query write verification failed for {path}")
            checksums[split][path.stem] = checksum
        done = total - len(pending)
        if i == 1 or i % args.log_every == 0 or done == total:
            log_line(f"[G33 ROI] {subject} | 쿼리 {done}/{total} ({done / total:.1%})")
    for split, keys in splits.items():
        if len(checksums[split]) != len(keys):
            raise ValueError(f"Incomplete G33 query cache for {subject} {split}")
        receipt = root / split / "ready.json"
        if not receipt.exists() or previous[split] != checksums[split]:
            _write_receipt(
                receipt,
                {"subject": subject, "bank": digest, "queries": checksums[split]},
            )
    log_line(f"[G33 ROI] {subject} | float32 쿼리 [{N_ROIS},{bank.size(-1)}] | {root}")


def _reference_splits(args):
    """Share the exact UID split and subject constraints between build and import."""
    for subjects in (args.peers, args.subs):
        if (
            not subjects
            or len(set(subjects)) != len(subjects)
            or not all(map(is_component, subjects))
        ):
            raise ValueError("G33 expects distinct subject folder names")
    if not set(args.subs) <= set(args.peers):
        raise ValueError("Every G33 target subject must be included in the peer bank")
    splits = {"train": read_keys(args.data_root, "train")}
    uids = {key.split("/")[1] for key in splits["train"]}
    train_only = getattr(args, "train_only", False)
    if not train_only or (args.data_root / "annotations/core_test_list.txt").is_file():
        test = read_keys(args.data_root, "test")
        if uids.intersection(key.split("/")[1] for key in test):
            raise ValueError("G33 train/test UID overlap")
        if not train_only:
            splits["test"] = test
    train, _ = split_for_v4(uids, args.hold)
    selected = set(train)
    refs = [key for key in splits["train"] if key.split("/")[1] in selected]
    if len(refs) < 2:
        raise ValueError("G33 needs at least two reference UIDs after --hold")
    if len(args.peers) > 1 and len(refs) == 2:
        raise ValueError("Peer contrast needs at least three training UIDs after --hold.")
    return splits, refs


def _reuse_queries(args, source, subject, split, uids, state, digest):
    """Import held-out and test queries. Training references already live in bank.pt."""
    src = source / subject / "g33"
    dst = args.out / subject / "g33"
    if not (dst / split / "queries").resolve().is_relative_to(args.out.resolve()):
        raise ValueError(f"Destination G33 queries must be inside --out: {dst}")
    meta = read_json(src / "manifest.json")
    part = read_json(src / split / "manifest.json")
    annotation = args.data_root / "annotations" / f"core_{split}_list.txt"
    if (
        meta.get("format") != "g33-queries-v1"
        or meta.get("source") != "roi"
        or meta.get("hold") != args.hold
        or meta.get("width") != state["bank_h"].size(-1)
        or part.get("bank") != digest
        or part.get("subject") != subject
        or part.get("annotation") != fingerprint([annotation])
    ):
        raise ValueError(f"Incompatible G33 {split} annotations or query metadata in {src}")
    rows = load_queries(src, subject, state, digest, split, uids)
    record_run(dst, meta)
    folder = dst / split
    record_run(folder, part)
    queries = folder / "queries"
    queries.mkdir(exist_ok=True)
    hashes = {}
    for uid, row in zip(uids, rows):
        path = queries / f"{uid}.npy"
        hashes[uid] = hashlib.sha256(row).hexdigest()
        if _read_query(path, row.shape[-1], hashes[uid]) is None:
            (folder / "ready.json").unlink(missing_ok=True)
            _save_token(path, row)
    receipt = {"subject": subject, "bank": digest, "queries": hashes}
    ready = folder / "ready.json"
    if not ready.is_file() or read_json(ready) != receipt:
        _write_receipt(ready, receipt)
    log_line(f"[G33 REUSE] {subject} | {split} 쿼리 {len(uids)}개 | {src}")


@torch.inference_mode()
def reuse_g33(args, source):
    """Reuse an explicit cache snapshot without accessing scans, atlas, ViT or CUDA."""
    source = Path(source).resolve()
    out = args.out.resolve()
    if out.is_relative_to(source) or source.is_relative_to(out):
        raise ValueError("--reuse-g33 and --out must be separate experiment roots.")
    splits, refs = _reference_splits(args)
    src, dest = source / "roi_bank", out / "roi_bank"
    if not dest.resolve().is_relative_to(out):
        raise ValueError(f"Destination G33 Bank must be inside --out: {dest}")
    meta = read_json(src / "manifest.json")
    expected = dict(
        format="g33-roi-v1",
        subjects=list(args.peers),
        refs=refs,
        roi_names=list(ROI_NAMES),
        frames=list(FRAMES),
        hold=args.hold,
    )
    changed = [key for key, value in expected.items() if meta.get(key) != value]
    if changed:
        raise ValueError(f"Incompatible --reuse-g33 cache at {src}. Check {changed}.")
    state, digest = _read_bank(src, args.subs)
    record_run(dest, meta)
    _import_bank(src, dest, meta)
    if (
        read_json(dest / "ready.json").get("bank") != digest
        or fingerprint([dest / "bank.pt"]) != digest
    ):
        raise ValueError(f"Invalid copied G33 Bank at {dest}. Choose a new --out.")
    ref_set = set(refs)
    for split, keys in splits.items():
        uids = [key.split("/")[1] for key in keys if key not in ref_set]
        if uids:
            for subject in args.subs:
                _reuse_queries(args, source, subject, split, uids, state, digest)
    log_line(f"[G33 REUSE] 참조 {len(refs)}개 | {src} → {dest}")
    return dest / "bank.pt"


@torch.inference_mode()
def run_g33(args):
    """Build one frozen reference bank and cache ROI queries for the requested targets."""
    if min(args.bs, args.log_every) < 1:
        raise ValueError("G33 needs a positive batch size and log interval")
    splits, refs = _reference_splits(args)
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Try g33 --device cpu for G33.")
    state, digest = _bank(args, refs)
    for subject in args.subs:
        _queries(args, subject, splits, state, digest)
    return args.bank_dir / "bank.pt"
