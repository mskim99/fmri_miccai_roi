"""Shared frozen inputs for V18. No learned projections or retrieval banks here."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from preprocess import FRAMES, is_component, load_fmri, read_keys
from train.model import _read_encoder
from train.roi_masks import (
    GRID,
    P,
    PATCH,
    ROI_NAMES,
    fit_mask,
    load_masks,
    patch_mean,
    read_atlas,
)

FULL_SHAPE = (P + 1, 1024)
ROI_SHAPE = (len(ROI_NAMES), 3, 8, 1024)
_FILES = {"full.npy": FULL_SHAPE, "local.npy": ROI_SHAPE}


def _prefit(a, sub, train, refs):
    """Check actual fit membership even when train_keys also lists validation UIDs."""
    source = a.roi_masks / f"{sub}.npz"
    with np.load(source, allow_pickle=False) as z:
        if not {"train_keys", "used_keys"} <= set(z.files):
            raise ValueError(
                f"{source}: missing mask fit metadata. Supply atlas priors."
            )
        declared = z["train_keys"].astype(str).tolist()
        used = z["used_keys"].astype(str).tolist()
        if len(set(declared)) != len(declared) or set(declared) not in (
            set(train),
            set(refs),
        ):
            raise ValueError(f"{source}: unexpected training IDs")
        if len(used) != len(refs) or set(used) != set(refs):
            raise ValueError(
                f"{source}: used_keys must match fit IDs exactly. Refit from atlas."
            )
        if "patch_size" in z and z["patch_size"].item() != PATCH:
            raise ValueError(f"{source}: unexpected patch size")
    return load_masks(a.roi_masks, [sub], declared, available_keys={sub: used})[0]


def _scan(a, sub, key):
    return a.data_root / sub / "npy_data" / f"{key}.npy"


def validate(a, refs, keys):
    """Read-only validation of the selected fit, validation or test inputs."""
    train = read_keys(a.data_root, "train")
    test = (
        read_keys(a.data_root, "test")
        if (a.data_root / "annotations/core_test_list.txt").is_file()
        else []
    )
    if {k.split("/")[1] for k in train} & {k.split("/")[1] for k in test}:
        raise ValueError("Train/test UID overlap")
    refs, keys = list(refs), list(keys)
    if len(refs) < 2 or len(set(refs)) != len(refs) or not set(refs) <= set(train):
        raise ValueError("Expected at least two distinct core_train references")
    if (
        not keys
        or len(keys) != len(set(keys))
        or not any(
            set(keys) <= allowed
            for allowed in (set(refs), set(train) - set(refs), set(test))
        )
    ):
        raise ValueError(
            "Use distinct keys from just one split (fit, validation or test)"
        )
    if not a.subjects or len(set(a.subjects)) != len(a.subjects):
        raise ValueError("Expected unique subject names")
    cfg = a.encoder_config
    if (
        tuple(cfg["image_size"]),
        cfg["patch_size"],
        cfg["in_chans"],
        cfg["embed_dim"],
    ) != ((256, 256), PATCH, 1, FULL_SHAPE[-1]):
        raise ValueError(
            "Expected fMRI ViT with 256x256x1 inputs, patch=16 and width=1024"
        )
    if len(a.layers) != ROI_SHAPE[1] or not all(
        isinstance(i, int) and 1 <= i <= cfg["encoder_depth"] for i in a.layers
    ):
        raise ValueError("Select three one-based ViT blocks within encoder_depth")
    if bool(a.atlas_dir) == bool(a.roi_masks):
        raise ValueError("Provide exactly one atlas directory or fitted mask directory")
    if a.g33_bs < 1 or not np.isfinite(a.tau) or a.tau <= 0:
        raise ValueError("Expected positive g33_bs and finite positive tau")
    for sub in a.subjects:
        if not is_component(sub):
            raise ValueError(f"Invalid subject ID {sub!r}")
        if sub not in a.encoders or not a.encoders[sub].is_file():
            raise FileNotFoundError(
                f"Missing frozen ViT for {sub}: {a.encoders.get(sub)}"
            )
        if a.atlas_dir:
            read_atlas(a.atlas_dir / f"{sub}.npz", sub)
        else:
            _prefit(a, sub, train, refs)
        for key in dict.fromkeys(refs + keys):
            scan = _scan(a, sub, key)
            if not scan.is_file():
                raise FileNotFoundError(f"Missing fMRI scan: {scan}")


def _mask(a, sub, refs):
    if not a.atlas_dir:
        return _prefit(a, sub, read_keys(a.data_root, "train"), refs)
    atlas, bg = read_atlas(a.atlas_dir / f"{sub}.npz", sub)
    bold = np.empty((len(refs), len(FRAMES), P), dtype=np.float64)
    for i, key in enumerate(refs):
        bold[i] = patch_mean(load_fmri(a.data_root, sub, key).numpy())
    return fit_mask(bold.reshape(-1, P), atlas, bg, tau=a.tau)[0]


def _layout(mask, device):
    """Eight fixed 2x4 Gaussian bins, normalized on each ROI's own patch support."""
    centres = torch.cartesian_prod(torch.arange(2), torch.arange(4)).float() + 0.5
    spans = torch.tensor([GRID / 2, GRID / 4])
    result = []
    for weights in torch.as_tensor(mask, device="cpu", dtype=torch.float32):
        ids = torch.where(weights > 0)[0]
        if not ids.numel():
            raise ValueError("Empty ROI support")
        pos = (torch.stack([ids // GRID, ids % GRID], 1).float() + 0.5) / spans
        logits = weights[ids].log()[None] - 2 * (centres[:, None] - pos).square().sum(
            -1
        )
        pixels = (
            (weights > 0)
            .view(GRID, GRID)
            .repeat_interleave(PATCH, 0)
            .repeat_interleave(PATCH, 1)
        )
        result.append(
            (ids.to(device), pixels.to(device), logits.softmax(-1).to(device))
        )
    return result


def _normalize(frames, valid):
    """Estimate per-frame statistics solely on non-padding pixels of this field."""
    count = valid.sum((-1, -2), keepdim=True).clamp_min(1)
    mean = frames.masked_fill(~valid, 0).sum((-1, -2), keepdim=True) / count
    centered = (frames - mean).masked_fill(~valid, 0)
    sd = (centered.square().sum((-1, -2), keepdim=True) / count).sqrt()
    return (centered / (sd + 1e-6)).unsqueeze(1)


@torch.inference_mode()
def _encode(encoder, scans, layout, layers, bf16):
    """Average time in fp32. Each ROI runs its own attention from block one."""
    n, t = scans.shape[:2]
    frames = scans.flatten(0, 1).float()
    if not frames.isfinite().all():
        raise ValueError("Nonfinite fMRI observations")
    valid = frames.ne(0)
    x = _normalize(frames, valid)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        tokens = encoder.forward_encoder_wo_pred(x)
    full = tokens.float().unflatten(0, (n, t)).mean(1)
    regions = []
    for ids, pixels, pool in layout:
        x = _normalize(frames, valid & pixels)
        taps = {}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            patches = encoder.patch_embed(x).index_select(1, ids)
            patches = patches + encoder.pos_embed[:, 1:].index_select(1, ids)
            cls = encoder.cls_token + encoder.pos_embed[:, :1]
            seq = torch.cat([cls.expand(n * t, -1, -1), patches], dim=1)
            for i, block in enumerate(encoder.blocks, 1):
                seq = block(seq)
                if i in layers:
                    # Never feed an intermediate normalization into the next block.
                    taps[i] = (
                        encoder.norm(seq)[:, 1:].float().unflatten(0, (n, t)).mean(1)
                    )
                if i == max(layers):
                    break
        regions.append(pool @ torch.stack([taps[i] for i in layers], dim=1))
    return full, torch.stack(regions, dim=1)


def _digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _source(a, sub, refs, keys, encoder_sha, bf16):
    scans = []
    for key in dict.fromkeys(refs + keys):
        s = _scan(a, sub, key).stat()
        scans.append((key, s.st_size, s.st_mtime_ns, s.st_ctime_ns))
    return _digest(
        dict(
            schema="v18-frozen-taps-v1",
            subject=sub,
            data=str(a.data_root.resolve()),
            keys=keys,
            fit=refs,
            scans=scans,
            frames=FRAMES,
            roi_names=ROI_NAMES,
            atlas=bool(a.atlas_dir),
            tau=a.tau if a.atlas_dir else None,
            mask=_sha((a.atlas_dir or a.roi_masks) / f"{sub}.npz"),
            encoder=encoder_sha,
            config=a.encoder_config,
            layers=a.layers,
            bf16=bf16,
        )
    )


def _build(a, sub, refs, keys, folder, bf16):
    mask = _mask(a, sub, refs)
    np.save(folder / "mask.npy", mask, allow_pickle=False)
    layout = _layout(mask, a.device)
    with torch.random.fork_rng(devices=[]):
        encoder, report = _read_encoder(
            a.encoders[sub], SimpleNamespace(**a.encoder_config)
        )
    encoder.eval().requires_grad_(False).to(a.device)
    counts = dict(zip(ROI_NAMES, (mask > 0).sum(1).tolist()))
    print(
        f"[V18 frozen] {sub} {report} | patches={counts} | layers={a.layers}",
        flush=True,
    )
    if P in counts.values():
        print(
            f"[V18 warning] {sub}: an ROI covers the full field. Check atlas support.",
            flush=True,
        )
    arrays = [
        np.lib.format.open_memmap(
            str(folder / file), mode="w+", dtype=np.float16, shape=(len(keys), *shape)
        )
        for file, shape in _FILES.items()
    ]
    for start in range(0, len(keys), a.g33_bs):
        batch = keys[start : start + a.g33_bs]
        scans = torch.stack([load_fmri(a.data_root, sub, k) for k in batch])
        results = _encode(encoder, scans.to(a.device), layout, a.layers, bf16)
        end = start + len(batch)
        for dest, values in zip(arrays, results):
            values = values.half()
            if values.shape != dest[start:end].shape or not values.isfinite().all():
                raise ValueError(f"Invalid V18 tokens for {sub} in {batch}")
            dest[start:end] = values.cpu().numpy()
        if start % (10 * a.g33_bs) == 0 or end == len(keys):
            print(f"[V18 frozen] {sub} {end}/{len(keys)}", flush=True)
    for dest in arrays:
        dest.flush()


def _receipt(folder, source, refs, keys):
    return dict(
        source=source,
        fit=refs,
        keys=keys,
        sha256={f: _sha(folder / f) for f in (*_FILES, "mask.npy")},
    )


@contextmanager
def _writer(folder):
    """Avoid duplicate ViT work on Linux. Publication is atomic on all platforms."""
    if folder.exists() or os.name != "posix":
        yield
        return
    import fcntl

    with folder.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _cached(a, sub, refs, keys, encoder_sha, bf16):
    source = _source(a, sub, refs, keys, encoder_sha, bf16)
    folder = a.cache_dir / f"v18-frozen-{sub}-{source}"
    # Independent A and A+B jobs may race. Never publish a partial directory.
    with _writer(folder):
        if not folder.exists():
            with TemporaryDirectory(dir=a.cache_dir, prefix=".v18-frozen-") as name:
                tmp = Path(name)
                _build(a, sub, refs, keys, tmp, bf16)
                receipt = _receipt(tmp, source, refs, keys)
                (tmp / "ready.json").write_text(json.dumps(receipt), encoding="utf-8")
                try:
                    tmp.rename(folder)
                except OSError:
                    if not folder.is_dir():
                        raise
    meta = json.loads((folder / "ready.json").read_text(encoding="utf-8"))
    if meta != _receipt(folder, source, refs, keys):
        raise ValueError(f"Corrupt V18 cache: {folder}. Use a fresh --cache-dir.")
    arrays = []
    for file, shape in _FILES.items():
        z = np.load(str(folder / file), mmap_mode="r", allow_pickle=False)
        if z.dtype != np.float16 or z.shape != (len(keys), *shape):
            raise ValueError(f"Invalid V18 array: {folder / file}")
        arrays.append(z)
    print(f"[V18 frozen] verified {folder}", flush=True)
    return arrays[0], arrays[1], _digest(meta)


def prepare(a, refs, keys):
    """Return ordered subject lists of read-only memory maps and a provenance hash."""
    refs, keys = list(refs), list(keys)
    validate(a, refs, keys)
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    bf16 = bool(
        a.bf16
        and torch.device(a.device).type == "cuda"
        and torch.cuda.is_bf16_supported()
    )
    full, local, sources, encoders = [], [], [], {}
    for sub in a.subjects:
        path = a.encoders[sub].resolve()
        if path not in encoders:
            encoders[path] = _sha(path)
        x, z, sig = _cached(a, sub, refs, keys, encoders[path], bf16)
        full.append(x)
        local.append(z)
        sources.append(sig)
    return full, local, _digest(sources)
