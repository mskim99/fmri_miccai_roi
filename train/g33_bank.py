"""Frozen training-only G33 ROI banks, self-excluded matches and peer contrast."""

from __future__ import annotations

import hashlib
import json
from zipfile import BadZipFile

import numpy as np
import torch
from omegaconf import OmegaConf

from preprocess import FRAMES, is_component, read_keys
from train.g33_encoder import encode_batches, mask_for_subject
from train.g33_feat import _save_token, split_for_v4
from train.roi_bank import roi_match
from train.roi_masks import N_ROIS, P, ROI_NAMES
from train.run_io import fingerprint, log_line, record_run, save_torch, write_report


def _scan_revisions(root, subject, keys):
    """Catch changes without re-reading every full-resolution scan for a second time."""
    digest = hashlib.sha256()
    for key in keys:
        path = root / subject / "npy_data" / f"{key}.npy"
        stat = path.stat()
        digest.update(f"{key} {stat.st_size} {stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def _bank_inputs(args, refs):
    source = args.atlas_dir or args.roi_masks
    if not source:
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


def _encode(args, subject, mask, keys):
    done = 0
    for batch, rows in encode_batches(args, subject, args.encoders[subject], mask, keys):
        if (
            not batch
            or list(batch) != keys[done : done + len(batch)]
            or rows.ndim != 3
            or rows.shape[:2] != (len(batch), N_ROIS)
            or rows.size(2) < 2
            or not torch.isfinite(rows).all()
        ):
            raise ValueError(f"Invalid G33 descriptors or key order for {subject}")
        done += len(batch)
        yield batch, rows.float().cpu()
    if done != len(keys):
        raise ValueError(f"Incomplete G33 scans for {subject}: {done}/{len(keys)}")


def _bank(args, refs):
    """Publish one immutable snapshot before opening any held-out or test scan."""
    path = args.bank_dir / "bank.pt"
    receipt = args.bank_dir / "ready.json"
    s, k = len(args.peers), len(refs)
    log_line(f"[G33 BANK] 참조 확인 | 피험자 {s}명 | ROI {N_ROIS}개 | 학습 객체 {k}개")
    inputs = _bank_inputs(args, refs)
    record_run(args.bank_dir, inputs)
    if path.is_file() and receipt.is_file():
        digest = fingerprint([path])
        if json.loads(receipt.read_text(encoding="utf-8"))["bank"] != digest:
            raise ValueError(f"G33 Bank fingerprint mismatch in {path}. Choose a fresh --out.")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (
            state["subjects"] != list(args.peers)
            or state["refs"] != refs
            or state["roi_names"] != list(ROI_NAMES)
            or state["bank_h"].shape[:3] != (s, k, N_ROIS)
            or state["roi_masks"].shape != (s, N_ROIS, P)
            or not state["bank_ok"].all()
        ):
            raise ValueError(f"Invalid cached G33 bank: {path}")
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
    digest = fingerprint([path])
    write_report(receipt, {"bank": digest})
    log_line(f"[G33 BANK] 저장 완료 | {tuple(bank.shape)} | {path}")
    return state, digest


def _valid_pair(profile_path, weight_path, k, col):
    try:
        p, w = [np.load(f, allow_pickle=False, mmap_mode="r") for f in (profile_path, weight_path)]
        return (
            all(
                isinstance(x, np.ndarray)
                and x.dtype == np.float32
                and x.shape == (N_ROIS, k)
                and np.isfinite(x).all()
                for x in (p, w)
            )
            and (w >= 0).all()
            and np.allclose(w.sum(-1), 1.0, atol=1e-5)
            and (col < 0 or not (p[:, col].any() or w[:, col].any()))
        )
    except (OSError, ValueError, EOFError, BadZipFile):
        return False


def _profiles(args, subject, splits, state, digest, revision):
    root = args.out / subject / "g33"
    refs, peers = state["refs"], state["subjects"]
    record_run(
        root,
        {
            "format": "g33-roi-v1",
            "subject": subject,
            "source": "roi",
            "splits": fingerprint(
                args.data_root / f"annotations/core_{s}_list.txt" for s in ("train", "test")
            ),
            "hold": args.hold,
            "refs": refs,
            "peers": peers,
            "bank": digest,
            "roi_names": list(ROI_NAMES),
            "scans": revision,
        },
    )
    bank, valid = state["bank_h"], state["bank_ok"]
    sid = peers.index(subject)
    columns = {key: i for i, key in enumerate(refs)}
    pending, unseen, seen = {}, [], []
    for split, keys in splits.items():
        profiles, weights = (root / split / name for name in ("profiles", "weights"))
        for folder in (profiles, weights):
            folder.mkdir(parents=True, exist_ok=True)
            stale = {p.stem for p in folder.glob("*.npy")} - {k.split("/")[1] for k in keys}
            if stale:
                raise ValueError(f"Unexpected G33 UID in {folder}: {min(stale)}")
        for key in keys:
            name = key.split("/")[1] + ".npy"
            pair = (profiles / name, weights / name)
            if args.resume and _valid_pair(*pair, len(refs), columns.get(key, -1)):
                continue
            pending[key] = pair
            (seen if key in columns else unseen).append(key)
    total = len(pending)
    log_line(
        f"[G33 ROI] {subject} | 매칭 대상 {total}개 | 재사용 {sum(map(len, splits.values())) - total}개"
    )

    def queries():
        # Reuse bank rows as training queries. No second pass over training references.
        for start in range(0, len(seen), args.bs):
            batch = seen[start : start + args.bs]
            yield batch, bank[sid, [columns[key] for key in batch]]
        if unseen:
            yield from _encode(args, subject, state["roi_masks"][sid], unseen)

    for i, (batch, rows) in enumerate(queries(), 1):
        ids = torch.full((len(batch),), sid, dtype=torch.long, device=bank.device)
        excluded = torch.tensor([columns.get(key, -1) for key in batch], device=bank.device)
        profile, stats = roi_match(rows.to(bank.device), bank, valid, ids, excluded)
        p = profile.cpu().numpy()
        w = stats["roi_weights"].cpu().numpy()
        if not np.isfinite(p).all() or not np.isfinite(w).all():
            raise ValueError(f"Non-finite G33 ROI match for {subject} {batch}")
        for key, value, weight in zip(batch, p, w):
            f, g = pending.pop(key)
            _save_token(g, weight)
            _save_token(f, value)
        done = total - len(pending)
        if i == 1 or i % args.log_every == 0 or done == total:
            log_line(f"[G33 ROI] {subject} | 매칭 {done}/{total} ({done / total:.1%})")
    log_line(f"[G33 ROI] {subject} | 프로파일 및 가중치 [{N_ROIS},{len(refs)}] | {root}")


@torch.inference_mode()
def run_g33(args):
    """Build the shared reference bank once and match every requested subject."""
    for subjects in (args.peers, args.subs):
        if (
            not subjects
            or len(set(subjects)) != len(subjects)
            or not all(map(is_component, subjects))
        ):
            raise ValueError("G33 expects distinct subject folder names")
    if not set(args.subs) <= set(args.peers):
        raise ValueError("Every G33 target subject must be included in the peer bank")
    if min(args.bs, args.log_every) < 1:
        raise ValueError("G33 needs a positive batch size and log interval")
    splits = {s: read_keys(args.data_root, s) for s in ("train", "test")}
    uids = {key.split("/")[1] for key in splits["train"]}
    if uids.intersection(key.split("/")[1] for key in splits["test"]):
        raise ValueError("G33 train/test UID overlap")
    train, _ = split_for_v4(uids, args.hold)
    selected = set(train)
    refs = [key for key in splits["train"] if key.split("/")[1] in selected]
    if len(refs) < 2:
        raise ValueError("G33 needs at least two reference UIDs after --hold")
    if len(args.peers) == 1:
        log_line("[G33 ROI] 단일 피험자 | 비교 피험자가 없어 peer contrast 생략 | 자체 유사도 사용")
    elif len(refs) == 2:
        raise ValueError(
            "Peer contrast needs at least three training UIDs after --hold. With two, self-exclusion leaves only identical diagonal similarities."
        )
    else:
        log_line(f"[G33 ROI] peer contrast | 비교 집단 {', '.join(args.peers)}")
    # Require all scans for targets. Peer-only subjects need training references alone.
    # These revisions identify query outputs only, never the Bank or fitted masks.
    revisions = {
        sub: _scan_revisions(args.data_root, sub, splits["train"] + splits["test"])
        for sub in args.subs
    }
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Try g33 --device cpu or --g33-device cpu for G33.")
    state, digest = _bank(args, refs)
    for name in ("bank_h", "bank_ok"):
        state[name] = state[name].to(args.device)
    for subject in args.subs:
        _profiles(args, subject, splits, state, digest, revisions[subject])
    return args.bank_dir / "bank.pt"
