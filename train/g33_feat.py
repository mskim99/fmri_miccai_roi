"""Independent fMRI condition extraction and safe, split-specific token caches."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from preprocess import read_keys

TOKEN_SHAPE = (1374, 1024)


def split_for_v4(uids, hold):
    """Use exactly the same seeded ID split in retrieval and LoRA training."""
    uids = sorted(uids)
    if not 0 <= hold < 1 or (hold and len(uids) < 2):
        raise ValueError("V4 holdout requires at least two train UIDs and 0 <= hold < 1")
    n = min(len(uids) - 1, max(1, round(len(uids) * hold))) if hold else 0
    held = set(np.random.default_rng(0).permutation(uids)[:n].tolist())
    return [uid for uid in uids if uid not in held], sorted(held)


def input_lists(args):
    splits = {s: read_keys(args.data_root, s) for s in ("train", "test")}
    train = {k.split("/")[1]: k for k in splits["train"]}
    overlap = set(train).intersection(k.split("/")[1] for k in splits["test"])
    if overlap:
        raise ValueError(f"G33 train/test UID overlap: {min(overlap)}")
    if args.source != "retrieval":
        return splits, []
    ids, _ = split_for_v4(train, args.hold)
    if len(ids) < 2:
        raise ValueError(
            "G33 retrieval needs >=2 training references after --hold for self-exclusion"
        )
    return splits, [train[u] for u in ids]


def _valid_token(path):
    try:
        arr = np.load(path, allow_pickle=False, mmap_mode="r")
        return (
            isinstance(arr, np.ndarray)
            and arr.dtype == np.float16
            and arr.shape == TOKEN_SHAPE
            and np.isfinite(arr).all()
        )
    except (OSError, ValueError, EOFError, BadZipFile):
        return False


def _save_token(path, token):
    file = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    tmp = Path(file.name)
    try:
        with file:
            np.save(file, token, allow_pickle=False)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _batches(args, refs, todo):
    if args.source == "retrieval":
        from train.g33_retrieval import retrieve

        yield from retrieve(args, refs, todo["train"] + todo["test"])
    elif args.source == "torchscript":
        from train.g33_external import scripted

        yield from scripted(args, todo["train"] + todo["test"])
    elif args.source == "tokens":
        from train.g33_external import read_tokens

        for split, keys in todo.items():
            if keys:
                yield from read_tokens(args, split, keys)
    else:
        raise ValueError(f"Unknown G33 source: {args.source}")


def extract_g33(args):
    """The extractor never optimizes weights or reads an image target from the test split."""
    if args.bs < 1 or args.log_every < 1:
        raise ValueError("G33 batch size and log interval must be positive")
    splits, refs = input_lists(args)
    todo, paths, counts = {}, {}, {}
    for split, keys in splits.items():
        folder = args.out / split / "tokens"
        folder.mkdir(parents=True, exist_ok=True)
        expected = {k.split("/")[1] for k in keys}
        extra = {p.stem for p in folder.glob("*.npy")} - expected
        if extra:
            raise ValueError(f"Unexpected G33 UID in {folder}: {min(extra)}")
        todo[split] = []
        for key in keys:
            path = folder / f"{key.split('/')[1]}.npy"
            if not (args.resume and _valid_token(path)):
                todo[split].append(key)
                paths[key] = path
        counts[split] = len(keys)
        print(
            f"[G33] {args.subject} {split} | 입력 {args.source} | 전체 {len(keys)} "
            f"| 추출 {len(todo[split])} | 재사용 {len(keys) - len(todo[split])}",
            flush=True,
        )
    total = len(paths)
    if total:
        for i, (keys, tokens) in enumerate(_batches(args, refs, todo), 1):
            batch = np.asarray(tokens)
            if batch.shape != (len(keys), *TOKEN_SHAPE) or batch.dtype.kind != "f":
                raise ValueError(f"Invalid G33 token shape or type: {batch.shape} {batch.dtype}")
            with np.errstate(over="ignore"):
                batch = batch.astype(np.float16, copy=False)
            if not np.isfinite(batch).all():
                raise ValueError(f"Non-finite G33 fp16 output for {keys}")
            for key, token in zip(keys, batch):
                if key not in paths:
                    raise ValueError(f"Duplicate or unexpected G33 key: {key}")
                _save_token(paths.pop(key), token)
            done = total - len(paths)
            if i == 1 or i % args.log_every == 0 or done == total:
                print(
                    f"[G33] {args.subject} | 저장 {done}/{total} ({done / total:.1%})", flush=True
                )
        if paths:
            raise ValueError(f"Incomplete G33 output: missing {next(iter(paths))}")
    print(f"[G33] {args.subject} 완료 | fp16 {TOKEN_SHAPE} | {args.out}", flush=True)
    return counts
