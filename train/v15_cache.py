"""V15 G33 preparation. Share only frozen full-field ViT tokens across experiments.

Each run fits its own train-only normalization and ROI masks. Together with
the reference IDs and the model's initial projected rows, these represent the
G33 bank without storing six redundant masked copies of the same rows.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from preprocess import FRAMES, _exclude_test, is_component, load_fmri, read_keys
from train.g33_encoder import _prefit, mask_for_subject
from train.model import _read_encoder
from train.roi_masks import P, ROI_NAMES, read_atlas
from train.run_io import fingerprint, log_line, read_json, write_report

SHAPE = (len(FRAMES), P + 1, 1024)


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _scan(root, sub, key):
    return root / sub / "npy_data" / f"{key}.npy"


def validate_inputs(args, refs, held):
    """Fail before allocating GPU memory or touching an experiment directory."""
    train = read_keys(args.data_root, "train")
    keys = list(refs) + list(held)
    if len(refs) < 2 or len(keys) != len(set(keys)) or not set(keys) <= set(train):
        raise ValueError("V15 needs disjoint core_train lists with at least two references")
    if (args.data_root / "annotations/core_test_list.txt").is_file():
        _exclude_test(args.data_root, [key.split("/")[1] for key in train])
    if not args.subjects or len(set(args.subjects)) != len(args.subjects):
        raise ValueError("V15 requires unique subject IDs")
    if bool(args.atlas_dir) == bool(args.roi_masks):
        raise ValueError("Use one aligned atlas directory or one fitted mask directory")
    cfg = args.encoder_config
    if (
        tuple(cfg["image_size"]),
        cfg["patch_size"],
        cfg["in_chans"],
        cfg["embed_dim"],
    ) != ((256, 256), 16, 1, SHAPE[-1]):
        raise ValueError("V15 requires a 256x256 single-channel ViT with 16x16 patches, dim 1024")
    if args.g33_bs < 1 or not np.isfinite(args.tau) or args.tau <= 0:
        raise ValueError("G33 requires positive batch size and mask temperature")
    for sub in args.subjects:
        if not is_component(sub):
            raise ValueError(f"Invalid subject {sub!r}")
        if not args.encoders[sub].is_file():
            raise FileNotFoundError(f"Missing pretrained fMRI ViT for {sub}: {args.encoders[sub]}")
        if args.atlas_dir:
            read_atlas(args.atlas_dir / f"{sub}.npz", sub)
        else:
            _prefit(args.roi_masks / f"{sub}.npz", sub, train, refs)
        for key in keys:
            path = _scan(args.data_root, sub, key)
            if not path.is_file():
                raise FileNotFoundError(f"Missing V15 fMRI scan: {path}")


@torch.no_grad()
def encode_frames(encoder, scans, *, bf16=False):
    """S3 full-field frame normalization, preserving CLS and all 256 patches."""
    m = (scans != 0).to(scans.dtype)
    count = m.sum((-2, -1), keepdim=True).clamp_min(1)
    mean = (scans * m).sum((-2, -1), keepdim=True) / count
    sd = (((scans - mean).square() * m).sum((-2, -1), keepdim=True) / count).sqrt()
    x = (scans - mean) / (sd + 1e-6) * m
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        tokens = encoder.forward_encoder_wo_pred(x.reshape(-1, 1, 256, 256))
    return tokens.view(len(scans), *SHAPE)


def _encode(args, sub, keys, folder, bf16):
    # Initializing the frozen ViT must not change the seeded downstream model.
    with torch.random.fork_rng(devices=[]):
        encoder, report = _read_encoder(args.encoders[sub], SimpleNamespace(**args.encoder_config))
    log_line(f"[V15 ViT] {sub} | {report}")
    encoder.eval().requires_grad_(False).to(args.device)
    # Stream NPY payloads. A failed/partial write never becomes a cache hit.
    path = folder / "tokens.npy"
    with path.open("wb") as stream:
        np.lib.format.write_array_header_2_0(
            stream,
            {
                "shape": (len(keys), *SHAPE),
                "descr": np.dtype(np.float16).str,
                "fortran_order": False,
            },
        )
        for start in range(0, len(keys), args.g33_bs):
            batch = keys[start : start + args.g33_bs]
            scans = torch.stack([load_fmri(args.data_root, sub, key) for key in batch])
            tokens = encode_frames(encoder, scans.to(args.device), bf16=bf16).half()
            if not torch.isfinite(tokens).all():
                raise ValueError(f"Invalid fMRI ViT output for {sub} in {batch}")
            tokens.cpu().numpy().tofile(stream)
            done = start + len(batch)
            if not start or done == len(keys) or start % (10 * args.g33_bs) == 0:
                log_line(f"[V15 ViT] {sub} | {done}/{len(keys)}")
    write_report(folder / "ready.json", {"sha256": fingerprint([path]), "keys": keys})


def _tokens(args, sub, keys, encoder_id):
    scans = []
    for key in keys:
        info = _scan(args.data_root, sub, key).stat()
        scans.append((key, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    bf16 = (
        getattr(args, "bf16", True)
        and torch.device(args.device).type == "cuda"
        and torch.cuda.is_bf16_supported()
    )
    source_id = _digest(
        {
            "schema": "s3-full-field-fp16-v1",
            "root": str(args.data_root.resolve()),
            "subject": sub,
            "frames": FRAMES,
            "scans": scans,
            "encoder": encoder_id,
            "config": args.encoder_config,
            "bf16": bf16,
        }
    )
    folder = args.cache_dir / f"{sub}-{source_id}"
    if not folder.exists():
        if args.resume:
            raise FileNotFoundError(f"Original V15 cache unavailable or inputs changed: {folder}")
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.cache_dir, prefix=".vit-") as tmp:
            _encode(args, sub, keys, Path(tmp), bf16)
            try:
                Path(tmp).rename(folder)
            except OSError:
                # Another variant may have finished the same extraction concurrently.
                if not folder.is_dir():
                    raise
    else:
        log_line(f"[V15 ViT] {sub} | checking frozen frame cache")
    path = folder / "tokens.npy"
    receipt = read_json(folder / "ready.json")
    sha = fingerprint([path])
    if receipt.get("sha256") != sha or receipt.get("keys") != keys:
        raise ValueError(f"Corrupted V15 ViT cache at {folder}. Use a fresh cache directory.")
    data = np.load(str(path), mmap_mode="r", allow_pickle=False)
    if data.dtype != np.float16 or data.shape != (len(keys), *SHAPE):
        raise ValueError(f"Invalid frame cache shape or dtype at {path}")
    return data, {"source": source_id, "tokens": sha}


def _stats(data, rows):
    """Population moments over training references and frames, one per patch/channel."""
    total = np.zeros(SHAPE[1:], np.float64)
    square = np.zeros_like(total)
    for i in range(0, len(rows), 4):
        x = data[rows[i : i + 4]].astype(np.float64)
        total += x.sum(axis=(0, 1))
        np.square(x, out=x)
        square += x.sum(axis=(0, 1))
    count = len(rows) * len(FRAMES)
    mu = total / count
    sd = np.sqrt(np.maximum(square / count - mu**2, 0)) + 1e-6
    return np.stack((mu, sd)).astype(np.float32)


class FrameCache:
    def __init__(self, arrays, order, stats, masks, identity):
        self.arrays, self.order = arrays, order
        self.mean = torch.from_numpy(stats[:, 0].copy())
        self.sd = torch.from_numpy(stats[:, 1].copy())
        self.masks = torch.stack(masks)
        self.identity = identity

    def batch(self, pairs):
        # Copy only the selected rows out of read-only mappings.
        items = []
        for s, i in pairs:
            if not 0 <= s < len(self.arrays) or not 0 <= i < len(self.order):
                raise IndexError("Use refs + held row indices when fetching ViT features")
            items.append(self.arrays[s][self.order[i]])
        return torch.from_numpy(np.stack(items))


def prepare_cache(args, refs, held):
    """Prepare new G33 factors or verify the exact same run during explicit resume."""
    refs, held = list(refs), list(held)
    validate_inputs(args, refs, held)
    root = args.bank_dir
    if not args.resume and root.exists() and any(root.iterdir()):
        raise FileExistsError(f"V15 never imports a previous ROI bank. Choose a new run: {root}")
    if args.resume and not (root / "bank.json").is_file():
        raise FileNotFoundError(f"Cannot resume without {root / 'bank.json'}")

    keys = sorted(refs + held)
    lookup = {key: i for i, key in enumerate(keys)}
    order = [lookup[key] for key in refs + held]
    arrays, frames, encoders = [], {}, {}
    for sub in args.subjects:
        path = args.encoders[sub].resolve()
        if path not in encoders:
            encoders[path] = fingerprint([path])
        tokens, frames[sub] = _tokens(args, sub, keys, encoders[path])
        arrays.append(tokens)

    sources = args.atlas_dir or args.roi_masks
    inputs = {
        "format": "g33-full-field-v15-v1",
        "variant": args.variant,
        "subjects": list(args.subjects),
        "refs": refs,
        "held": held,
        "frames": frames,
        "roi_names": list(ROI_NAMES),
        "mask_source": "atlas" if args.atlas_dir else "prefit",
        "tau": args.tau,
        "roi_inputs": fingerprint([sources / f"{sub}.npz" for sub in args.subjects]),
    }
    files = [root / "masks" / f"{sub}.npz" for sub in args.subjects]
    stats_path = root / "feature_stats.npy"
    if args.resume:
        record = read_json(root / "bank.json")
        if record["inputs"] != inputs or record["factors"] != fingerprint(files + [stats_path]):
            raise ValueError(f"G33 V15 bank, inputs or split changed at {root}")
        train = read_keys(args.data_root, "train")
        masks = [
            torch.from_numpy(_prefit(path, sub, train, refs))
            for path, sub in zip(files, args.subjects)
        ]
        stats = np.load(stats_path, allow_pickle=False)
    else:
        log_line(f"[V15 G33] building new {args.variant} bank, {len(refs)} references")
        masks = [mask_for_subject(args, sub, refs) for sub in args.subjects]
        stats = np.stack([_stats(array, order[: len(refs)]) for array in arrays])
        np.save(stats_path, stats, allow_pickle=False)
        record = {"inputs": inputs, "factors": fingerprint(files + [stats_path])}
        write_report(root / "bank.json", record)
    return FrameCache(arrays, order, stats, masks, _digest(record))
