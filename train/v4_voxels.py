"""Build missing V4 training occupancies from ShapeNetCore OBJ surfaces."""

import os
import zlib
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

from preprocess import _exclude_test, _slat_sources, read_keys
from train.v4_targets import load_voxel


def _surface_voxels(payload):
    try:
        import trimesh
    except ImportError as exc:
        raise ValueError("V4 voxel preparation requires trimesh>=4.4.") from exc

    # Match prep_shape_targets.py. V4 applies its axis rotation later, in encz.
    mesh = trimesh.load(
        BytesIO(payload), file_type="obj", force="mesh", process=False, skip_materials=True
    )
    vertices = np.asarray(mesh.vertices)
    if not len(mesh.faces) or not np.isfinite(vertices).all() or not 0 < mesh.area < np.inf:
        raise ValueError("Expected a finite, nonempty OBJ surface.")
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    points, _ = trimesh.sample.sample_surface(mesh, 200_000, seed=0)
    points = (points - (lo + hi) / 2) / (hi - lo).max()
    indices = np.clip(np.floor((points + 0.5) * 64).astype(int), 0, 63)
    occupied = np.zeros((64, 64, 64), dtype=bool)
    occupied[tuple(indices.T)] = True
    return np.packbits(occupied.ravel())


def prepare_voxels(args, *, cached_latents=()):
    """Return failed ZIP members only. Never bypass a missing GT or an invalid archive."""
    failures = []
    items = [key.split("/") for key in read_keys(args.data_root, "train")]
    if (args.data_root / "annotations/core_test_list.txt").exists():
        _exclude_test(args.data_root, (uid for _, uid in items))
    items = [(s, u) for s, u in items if u not in cached_latents]
    print(f"[V4-VOXELS] 학습 복셀 {len(items)}개 확인 중 | {args.voxels}", flush=True)
    jobs = defaultdict(list)
    for synset, uid in items:
        path = args.voxels / f"{uid}.npy"
        if path.exists():
            load_voxel(path)
        else:
            jobs[synset].append(uid)
    total = sum(map(len, jobs.values()))
    print(f"[V4-VOXELS] 기존 {len(items) - total}개 | 생성 대상 {total}개", flush=True)
    if not total:
        return failures
    if not args.gt_mesh:
        raise ValueError("V4 is missing packed voxels. Set paths.gt_mesh to ShapeNetCore.")

    args.voxels.mkdir(parents=True, exist_ok=True)
    done = 0
    with TemporaryDirectory(prefix=".v4-", dir=args.voxels) as tmp:
        for synset, uids in jobs.items():
            with _slat_sources(args.gt_mesh, synset, uids) as (sources, archive):
                for uid in uids:
                    src = sources.get(uid)
                    if src is None:
                        raise FileNotFoundError(
                            f"Missing V4 GT mesh for {synset}/{uid} under {args.gt_mesh}. "
                            f"Check {synset}.zip or {synset}/{uid}/models/model_normalized.obj."
                        )
                    print(
                        f"[V4-VOXELS] {done + len(failures) + 1}/{total} | {synset}/{uid}",
                        flush=True,
                    )
                    if isinstance(src, Path):
                        payload = src.read_bytes()
                    else:
                        # The shared ShapeNet index normalizes Windows ZIP separators.
                        if src not in archive.NameToInfo:
                            src = src.replace("/", "\\")
                        # Catch only member-level errors here. _slat_sources also
                        # wraps errors opening an entire ZIP, which must remain fatal.
                        try:
                            payload = archive.read(src)
                        except (BadZipFile, zlib.error) as exc:
                            if isinstance(exc, BadZipFile) and not str(exc).startswith(
                                "Bad CRC-32"
                            ):
                                raise
                            cause = "crc32" if isinstance(exc, BadZipFile) else "deflate"
                            message = f"{archive.filename} | {synset}/{uid} | {exc}"
                            if not getattr(args, "skip_corrupt_obj", False):
                                raise ValueError(
                                    f"Corrupt V4 OBJ: {message}. Repair it or use --skip-corrupt-obj."
                                ) from exc
                            failures.append(
                                {
                                    "uid": uid,
                                    "synset": synset,
                                    "archive": str(archive.filename),
                                    "member": src,
                                    "cause": cause,
                                    "error": str(exc),
                                }
                            )
                            print(f"[V4-VOXELS] 손상 OBJ 제외 | {message}", flush=True)
                            continue
                    try:
                        packed = _surface_voxels(payload)
                    except (ValueError, IndexError, TypeError, AttributeError) as exc:
                        raise ValueError(
                            f"V4 voxelization failed for {synset}/{uid}: {exc}"
                        ) from exc
                    path = args.voxels / f"{uid}.npy"
                    staged = Path(tmp) / path.name
                    np.save(staged, packed)
                    try:
                        os.link(staged, path)  # Publish atomically without overwriting another run.
                    except FileExistsError:
                        load_voxel(path)
                    done += 1
    print(
        f"[V4-VOXELS] 생성 완료 {done}/{total} | 제외 {len(failures)}개 | {args.voxels}", flush=True
    )
    return failures
