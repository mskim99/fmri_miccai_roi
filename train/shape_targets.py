"""Offline D targets. Only core_train_list objects, including the internal holdout."""

from __future__ import annotations

import hashlib
import zlib
from collections import defaultdict
from contextlib import ExitStack
from io import BytesIO
from os.path import expanduser
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

import preprocess
from train.g33_feat import _save_token, split_for_v4
from train.run_io import fingerprint, log_line, read_json, record_run, write_report

LATENT_SHAPE = (8, 16, 16, 16)
PACKED_BYTES = 64**3 // 8


def _train_items(args):
    # ShapeNet may omit leading zeroes. Check all aliases before reading any geometry.
    items = [key.split("/") for key in preprocess.read_keys(args.data_root, "train")]
    aliases = (alias for _, uid in items for alias in preprocess.shapenet_uids(uid))
    preprocess._exclude_test(args.data_root, aliases)
    return items


def _array(path):
    try:
        with path.open("rb") as stream:
            data = np.load(stream, allow_pickle=False)
            if not isinstance(data, np.ndarray):
                data.close()
                raise ValueError("Expected a single NumPy array")
            if stream.read(1):
                raise ValueError("Unexpected trailing bytes")
            return data
    except (EOFError, BadZipFile, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid NumPy array at {path}: {exc}") from exc


def _latent(folder, uid):
    if not preprocess.is_component(uid):
        raise ValueError(f"Invalid shape UID: {uid!r}")
    path = folder / f"{uid}.npy"
    data = _array(path)
    if data.shape != LATENT_SHAPE or data.dtype != np.float32 or not np.isfinite(data).all():
        raise ValueError(f"Expected a finite float32 {LATENT_SHAPE} TRELLIS latent at {path}")
    return data


def _settings(args):
    return {
        "model": str(args.model).rstrip("/"),
        "splits": fingerprint(
            args.data_root / f"annotations/core_{s}_list.txt" for s in ("train", "test")
        ),
    }


def _check_manifest(args, folder):
    # Older standalone v11 exports may have only .npy files.
    manifest = folder / "manifest.json"
    if manifest.exists():
        meta = read_json(manifest)
        expected = _settings(args)
        if (
            not isinstance(meta, dict)
            or str(meta.get("model")).rstrip("/") != expected["model"]
            or meta.get("splits") != expected["splits"]
        ):
            raise ValueError(f"Incompatible TRELLIS model or annotations at {manifest}")


def _folder(args, items):
    folder = args.out / "zgt"
    if args.zgt is None:
        return folder
    if not args.zgt.is_dir():
        raise FileNotFoundError(f"Missing shape cache directory: {args.zgt}")
    _check_manifest(args, args.zgt)
    if all((args.zgt / f"{uid}.npy").is_file() for _, uid in items):
        return args.zgt
    if any(p.resolve().is_relative_to(args.zgt.resolve()) for p in (folder, args.voxels)):
        raise ValueError("Incomplete read-only zgt cache. Choose separate output and voxel paths.")
    return folder


def _skipped(args, folder, items):
    """Only a validated experiment-local report can excuse a missing latent."""
    path = folder / "skipped_objs.json"
    if folder == args.zgt or not path.exists():
        return set()
    report = read_json(path)
    keys = {uid: synset for synset, uid in items}
    try:
        failures = report["skipped"]
        skipped = {row["uid"] for row in failures}
        valid = (
            isinstance(failures, list)
            and report["format"] == "cd-zip-obj-v1"
            and report["splits"] == _settings(args)["splits"]
            and report["total"] == len(items)
            and report["kept"] == len(items) - len(skipped)
            and len(skipped) == len(failures)
            and all(
                row["synset"] == keys[row["uid"]]
                and row["cause"] in ("crc32", "deflate")
                and not (folder / (row["uid"] + ".npy")).exists()
                for row in failures
            )
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid shape exclusion report at {path}") from exc
    if not valid:
        raise ValueError(f"Invalid shape exclusion report at {path}")
    if skipped:
        if not getattr(args, "skip_corrupt_obj", False):
            raise ValueError(f"Repair the corrupt OBJ members or enable --skip-corrupt-obj: {path}")
        train, _ = split_for_v4(keys, args.hold)
        if not set(train) - skipped:
            raise ValueError(f"No valid training shape targets remain. See {path}")
    return skipped


def load_shapes(args, uids):
    """Return CPU means, a resume digest and the validity mask for the flow loss."""
    import torch

    items = _train_items(args)
    allowed = {uid for _, uid in items}
    uids = list(uids)
    if len(uids) != len(allowed) or set(uids) != allowed:
        raise ValueError("Expected each core_train_list UID exactly once, including holdout")
    folder = _folder(args, items)
    if folder != args.zgt:
        _check_manifest(args, folder)
    skipped = _skipped(args, folder, items)
    valid = torch.tensor([uid not in skipped for uid in uids], dtype=torch.bool, device="cpu")
    rows = np.zeros((len(uids), *LATENT_SHAPE), dtype=np.float32)
    digest = hashlib.sha256()
    for i, uid in enumerate(uids):
        digest.update(uid.encode() + b"\0")
        if uid in skipped:
            digest.update(b"[missing:corrupt-obj]")
            continue
        rows[i] = _latent(folder, uid)
        digest.update(rows[i])
    return torch.from_numpy(rows), digest.hexdigest(), valid


def _packed(path):
    packed = _array(path)
    if packed.dtype != np.uint8 or packed.size != PACKED_BYTES or not packed.any():
        raise ValueError(
            f"Expected a nonempty packed 64³ occupancy ({PACKED_BYTES} uint8) at {path}"
        )
    return packed


def _surface_voxels(payload):
    import trimesh

    mesh = trimesh.load(
        BytesIO(payload), file_type="obj", force="mesh", process=False, skip_materials=True
    )
    vertices = np.asarray(mesh.vertices)
    if not len(mesh.faces) or not np.isfinite(vertices).all() or not 0 < mesh.area < np.inf:
        raise ValueError("Expected a finite, nonempty OBJ surface")
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    # Preserve the v11 normalization and deterministic surface sampling recipe.
    points, _ = trimesh.sample.sample_surface(mesh, 200_000, seed=0)
    points = (points - (lo + hi) / 2) / (hi - lo).max()
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Invalid normalized OBJ samples")
    indices = np.clip(np.floor((points + 0.5) * 64).astype(int), 0, 63)
    occupied = np.zeros((64, 64, 64), dtype=bool)
    occupied[tuple(indices.T)] = True
    return np.packbits(occupied)


def _objects(root, synset, uids, failures):
    """Prefer loose OBJs and lazily index at most one category ZIP at a time."""
    source = root / f"{synset}.zip"
    with ExitStack() as stack:
        index = None
        for uid in uids:
            candidates = list(preprocess.shapenet_uids(uid))
            files = (
                base / key / "models/model_normalized.obj"
                for key in candidates
                for base in (root / synset, root)
            )
            obj = next((p for p in files if p.is_file()), None)
            if obj:
                yield uid, obj.read_bytes()
                continue
            try:
                if index is None and source.is_file():
                    archive = stack.enter_context(ZipFile(source))
                    index = preprocess.index_shapenet_zip(archive, synset)
                if index:
                    member = next((index[k] for k in candidates if k in index), None)
                    if member:
                        try:
                            payload = archive.read(member)
                        except (BadZipFile, zlib.error) as exc:
                            crc = isinstance(exc, BadZipFile)
                            if failures is None or (crc and not str(exc).startswith("Bad CRC-32")):
                                raise
                            failures.append(
                                dict(
                                    uid=uid,
                                    synset=synset,
                                    archive=str(source),
                                    member=member.filename,
                                    cause="crc32" if crc else "deflate",
                                    error=str(exc),
                                )
                            )
                            log_line(f"[D] 손상 ZIP 멤버 | {synset}/{uid} | {exc}")
                            continue
                        yield uid, payload
                        continue
            except (BadZipFile, EOFError, zlib.error) as exc:
                raise ValueError(
                    f"Corrupt ShapeNet ZIP {source} for {synset}/{uid}: {exc}"
                ) from exc
            raise FileNotFoundError(
                f"Missing shape for {synset}/{uid}. Check {source} or "
                f"{root / synset / uid / 'models/model_normalized.obj'}."
            )


def _prepare_voxels(args, pending, failures):
    jobs = defaultdict(list)
    for synset, uid in pending:
        path = args.voxels / f"{uid}.npy"
        if path.exists():
            _packed(path)
        else:
            jobs[synset].append(uid)
    if not jobs:
        return
    if not args.gt_mesh:
        raise ValueError("Missing packed voxels. Set paths.gt_mesh to ShapeNetCore.")
    args.voxels.mkdir(parents=True, exist_ok=True)
    total = sum(map(len, jobs.values()))
    done = 0
    for synset, uids in jobs.items():
        for uid, payload in _objects(args.gt_mesh, synset, uids, failures):
            try:
                packed = _surface_voxels(payload)
            except (ValueError, IndexError, TypeError, AttributeError) as exc:
                raise ValueError(f"Voxelization failed for {synset}/{uid}: {exc}") from exc
            _save_token(args.voxels / f"{uid}.npy", packed)
            done += 1
            if done == 1 or done % args.log_every == 0 or done == total:
                log_line(f"[D] ShapeNet → 64³ | {done}/{total}")


def _encode(args, folder, pending):
    import torch

    from inference import _trellis_class

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise ValueError(
            "TRELLIS shape encoding requires CUDA for this device. Check trellis.python."
        )
    prefix = f"{expanduser(args.model).rstrip('/')}/ckpts/ss_enc_conv3d_16l8_fp16"
    log_line(f"[D] TRELLIS | {prefix} | {args.device}")
    _trellis_class(args)
    from trellis import models

    encoder = models.from_pretrained(prefix).to(args.device).eval().requires_grad_(False)
    with torch.inference_mode():
        for step, start in enumerate(range(0, len(pending), args.encz_bs), 1):
            batch = [uid for _, uid in pending[start : start + args.encz_bs]]
            packed = np.stack([_packed(args.voxels / f"{uid}.npy").ravel() for uid in batch])
            grid = torch.from_numpy(np.unpackbits(packed).reshape(-1, 64, 64, 64))
            # ShapeNet (x, y, z) maps to TRELLIS (x, 63-z, y).
            grid = grid.to(device=args.device, dtype=torch.float32).permute(0, 1, 3, 2).flip(2)
            means = encoder(grid[:, None], sample_posterior=False).float().cpu().numpy()
            if means.shape != (len(batch), *LATENT_SHAPE) or not np.isfinite(means).all():
                raise ValueError(f"Invalid TRELLIS posterior means {means.shape} for {batch}")
            for uid, mean in zip(batch, means):
                _save_token(folder / f"{uid}.npy", mean)
            done = start + len(batch)
            if step == 1 or step % args.log_every == 0 or done == len(pending):
                log_line(f"[D] TRELLIS z_gt | {done}/{len(pending)}")


def prepare_shapes(args) -> Path:
    """Validate v11 targets read-only. Fill any gaps in an experiment-local cache."""
    if args.encz_bs < 1 or args.log_every < 1:
        raise ValueError("encz_bs and log_every must be positive")
    items = _train_items(args)
    folder = _folder(args, items)
    if folder == args.zgt:
        for _, uid in items:
            _latent(folder, uid)
        log_line(f"[D] z_gt 재사용 | {len(items)}개 | {folder}")
        return folder
    settings = _settings(args)
    if args.zgt is not None:
        settings["source"] = str(args.zgt.resolve())
    if args.voxels.resolve() == folder.resolve():
        raise ValueError("Choose separate voxel and shape target directories")
    settings["voxels"] = str(args.voxels.resolve())
    record_run(folder, settings)
    pending = []
    for synset, uid in items:
        path = folder / f"{uid}.npy"
        if args.zgt is not None and (args.zgt / path.name).exists():
            data = _latent(args.zgt, uid)
            if not path.exists():
                _save_token(path, data)
            elif not np.array_equal(_latent(folder, uid), data):
                raise ValueError(
                    f"Cached latent differs from {args.zgt / path.name}. Choose a new --out."
                )
        elif path.exists():
            _latent(folder, uid)
        else:
            pending.append((synset, uid))
    log_line(f"[D] z_gt 재사용 {len(items) - len(pending)}/{len(items)} | 생성 {len(pending)}개")
    # Recheck missing shapes on every run so repaired members are automatically restored.
    failures = [] if getattr(args, "skip_corrupt_obj", False) else None
    _prepare_voxels(args, pending, failures)
    report = folder / "skipped_objs.json"
    if failures is not None or report.exists():
        write_report(
            report,
            dict(
                format="cd-zip-obj-v1",
                splits=settings["splits"],
                total=len(items),
                kept=len(items) - len(failures or ()),
                skipped=failures or [],
            ),
        )
        skipped = _skipped(args, folder, items)
        pending = [(s, u) for s, u in pending if u not in skipped]
        log_line(f"[D] 형상 손실 제외 {len(skipped)}/{len(items)} | {report}")
    if pending:
        _encode(args, folder, pending)
    return folder
