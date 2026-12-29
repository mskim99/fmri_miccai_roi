"""Read-only DINO inputs and split-local distance targets for ROI-PRISM V18.

Supervision only. Test labels, test DINO and test GT never populate the fit
memory. Geometry extras are imported only on request. No generation or rendering.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import torch
from torch.nn import functional as F

from preprocess import SYN, is_component, read_keys

TOKEN_SHAPE = (1374, 1024)
PREFIX = 5  # CLS and four register tokens, then 37x37 patches


def _uids(keys):
    if not keys:
        raise ValueError("Expected nonempty synset/UID keys")
    seen = set()
    for key in keys:
        syn, _, uid = key.partition("/")
        if syn not in SYN or not is_component(uid) or uid in seen:
            raise ValueError(f"Invalid or duplicate V18 key: {key!r}")
        seen.add(uid)
        yield uid


def _check_split(a, keys, test):
    root = Path(a.data_root)
    train = set(read_keys(root, "train"))
    # Validation is held out from the train roster, never taken from test.
    held_out = test and getattr(a, "split", None) != "val"
    held = set()
    if held_out or (root / "annotations/core_test_list.txt").is_file():
        held = set(read_keys(root, "test"))
        overlap = set(_uids(sorted(train))).intersection(_uids(sorted(held)))
        if overlap:
            raise ValueError(f"Train/test UID overlap: {min(overlap)}")
    outside = set(keys) - (held if held_out else train)
    if outside:
        raise ValueError(
            f"Unexpected UID in {'test' if held_out else 'train'} split: {min(outside)}"
        )
    list(_uids(keys))


def _arrays(folder, keys):
    if not folder or not Path(folder).is_dir():
        raise FileNotFoundError(f"Missing read-only DINO directory: {folder}")
    for uid in _uids(keys):
        path = Path(folder) / f"{uid}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing read-only DINO: {path}")
        arr = np.load(str(path), allow_pickle=False, mmap_mode="r")
        if isinstance(arr, np.lib.npyio.NpzFile):
            arr.close()
            raise ValueError(f"Expected a single DINO array: {path}")
        if (
            arr.dtype != np.float16
            or arr.shape != TOKEN_SHAPE
            or not np.isfinite(arr).all()
        ):
            raise ValueError(f"Expected finite fp16 DINO {TOKEN_SHAPE} at {path}")
        yield uid, arr


def validate(a, keys, *, test=False):
    """Check DINO and read GT payloads through EOF to validate ZIP CRC. No writes."""
    _check_split(a, keys, test)
    for _ in _arrays(a.gt_dino if test else a.dino, keys):
        pass
    need_cd = a.test_cd if test else a.teacher == "cd"
    if need_cd:
        with ExitStack() as stack:
            _verified_sources(a, keys, stack, test=test)


def load_dino(folder: Path, keys: list[str]) -> tuple[torch.Tensor, str]:
    """Read [N,1374,1024] on CPU in caller order, hashing keys and exact fp16 contents."""
    data = torch.empty(len(keys), *TOKEN_SHAPE, dtype=torch.float16, device="cpu")
    digest = hashlib.sha256()
    for i, (_, arr) in enumerate(_arrays(folder, keys)):
        dst = data[i].numpy()
        dst[:] = arr
        digest.update(keys[i].encode() + b"\x00")
        digest.update(memoryview(dst).cast("B"))
    return data, digest.hexdigest()


def _check_data(data, labels):
    if (
        not len(data)
        or data.shape != (len(labels), *TOKEN_SHAPE)
        or data.device.type != "cpu"
        or labels.shape != (len(data),)
        or labels.device.type != "cpu"
        or labels.dtype != torch.long
    ):
        raise ValueError("Expected CPU DINO [N,1374,1024] and CPU long labels [N]")


def _projection():
    """128 orthonormal columns of a signed Walsh-Hadamard matrix. No global RNG."""
    rng = np.random.default_rng(1801)
    columns = rng.choice(1024, size=128, replace=False)
    signs = rng.choice([-1, 1], size=(1024, 1))
    parity = np.array([i.bit_count() % 2 for i in range(1024)])
    basis = 1 - 2 * parity[np.arange(1024)[:, None] & columns]
    return torch.from_numpy((basis * signs / 32.0).astype(np.float32))


@torch.no_grad()
def values(data, labels, device):
    """Return CPU fp16 [N,16,128] per-UID *raw* values with no population statistics.

    Center only after excluding the current UID from the eligible class at
    lookup time. Subtracting a class mean here would leak the held-out target.
    """
    _check_data(data, labels)
    projection = _projection().to(device)
    out = torch.empty(len(data), 16, 128, dtype=torch.float16, device="cpu")
    for i in range(0, len(data), 16):
        p = data[i : i + 16, PREFIX:].to(device=device, dtype=torch.float32)
        p = p.transpose(1, 2).reshape(-1, 1024, 37, 37)
        pooled = F.adaptive_avg_pool2d(p, (4, 4)).flatten(2).transpose(1, 2)
        out[i : i + 16].copy_(pooled @ projection)
    if not torch.isfinite(out).all():
        raise ValueError("Non-finite projected DINO values")
    return out


@torch.no_grad()
def dino_geometry(data, labels):
    """Within-category MSE of spatially centered patch residuals, CPU fp32.

    Exact full patch grid. Accumulate Gram blocks on the token axis so that
    the full dataset is never copied to fp32. Off-category entries are +inf.
    """
    _check_data(data, labels)
    result = torch.full(
        (len(data), len(data)), torch.inf, device="cpu", dtype=torch.float32
    )
    for category in labels.unique():
        idx = torch.where(labels == category)[0]
        gram = torch.zeros(len(idx), len(idx), device="cpu", dtype=torch.float32)
        mean = torch.stack(
            [data[i, PREFIX:].mean(0, dtype=torch.float32) for i in idx]
        ).unsqueeze(1)
        for start in range(PREFIX, TOKEN_SHAPE[0], 64):
            block = (data[idx, start : start + 64].float() - mean).flatten(1)
            gram.addmm_(block, block.T)
        norm = gram.diagonal()
        # Same residual MSE as the DINO RSA reference in diagnostics.
        dist = (norm[:, None] - gram) + (norm[None, :] - gram.T)
        dist.clamp_min_(0).div_((TOKEN_SHAPE[0] - PREFIX) * TOKEN_SHAPE[1])
        result[idx[:, None], idx[None]] = dist
    return result


def dependencies():
    """Import and inspect optional CD dependencies without reading meshes."""
    from . import mesh_io
    import scipy
    import trimesh
    from scipy.spatial import cKDTree

    if not all(
        map(callable, (cKDTree, trimesh.load, mesh_io.reference, mesh_io.sample_points))
    ):
        raise ImportError(
            "CD requires scipy.spatial.cKDTree, trimesh.load and roi18.mesh_io"
        )
    return dict(
        numpy=np.__version__, scipy=scipy.__version__, trimesh=trimesh.__version__
    )


def _sources(a, keys, stack):
    from . import mesh_io

    versions = dependencies()
    if not a.gt_mesh or not Path(a.gt_mesh).is_dir():
        raise FileNotFoundError(f"Missing ShapeNet GT root: {a.gt_mesh}")
    if a.samples < 4 or a.seed < 0:
        raise ValueError("Need --samples >= 4 and a nonnegative seed")
    groups, archives, resolved = defaultdict(list), {}, set()
    for i, key in enumerate(keys):
        syn, uid = key.split("/")
        src = mesh_io.reference(Path(a.gt_mesh), syn, uid, archives, stack)
        if src is None:
            raise FileNotFoundError(f"Missing GT mesh {key} under {a.gt_mesh}")
        identity = (
            (src[0].filename, src[1].filename)
            if isinstance(src, tuple)
            else src.resolve()
        )
        if identity in resolved:
            raise ValueError(f"Multiple UIDs resolved to the same GT mesh: {key}")
        resolved.add(identity)
        groups[syn].append((key, i, src))
    return groups, versions


def _digest(src):
    digest = hashlib.sha256()
    with src[0].open(src[1]) if isinstance(src, tuple) else src.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_sources(a, keys, stack, *, test):
    """Verify each selected mesh, keeping only explicitly permitted fit exclusions.

    Missing files, ambiguous UIDs, bad archive directories, filesystem failures
    and held-out failures are always fatal. The cached matrix contains valid
    meshes only, in the same order and format as before this patch.
    """
    groups, versions = _sources(a, keys, stack)
    fixed = None if test else getattr(a, "fixed_cd_exclusions", None)
    skip = not test and fixed is None and getattr(a, "skip_corrupt_gt", False)
    pinned = set(fixed or ())
    if not pinned.issubset(keys):
        raise ValueError("Saved CD exclusions do not match the fit split")
    blocks, failures, excluded = {}, [], []
    for syn, rows in groups.items():
        approved, files = [], []
        for key, i, src in sorted(rows, key=lambda row: row[0]):
            if key in pinned:
                excluded.append(key)
                continue
            try:
                sha = _digest(src)
            except (BadZipFile, EOFError, zlib.error) as exc:
                if not isinstance(src, tuple):
                    raise ValueError(f"Cannot read GT {key} at {src}: {exc}") from exc
                label = f"{key} | {src[0].filename}!{src[1].filename} | {exc}"
                if not skip:
                    failures.append(label)
                else:
                    excluded.append(key)
                    print(f"[V18 CD excluded] {label}", flush=True)
                continue
            approved.append((key, i, src))
            files.append((key, sha))
        blocks[syn] = (approved, files)
    if failures:
        remedy = "Restore a verified copy of each listed OBJ or its ZIP."
        if not test and fixed is None:
            remedy += " For fit CD only, --skip-corrupt-gt masks those pairs."
        raise ValueError(
            f"Corrupt GT ZIP members ({len(failures)}). {remedy}\n"
            + "\n".join(failures)
        )
    if excluded:
        for syn, (rows, _) in blocks.items():
            # The sampler excludes a triplet, and KL requires >=2 more anchors.
            if len(rows) != len(groups[syn]) and len(rows) < 5:
                raise ValueError(
                    f"Only {len(rows)} valid GT meshes in {syn}. Restore GT to keep at least 5."
                )
        print(
            f"[V18 CD] valid={len(keys) - len(excluded)}/{len(keys)} | "
            f"excluded from CD only={sorted(excluded)} | fMRI/DINO retained",
            flush=True,
        )
    return blocks, versions


def _sample(src, key, a):
    from .mesh_io import sample_points

    seed = int.from_bytes(
        hashlib.sha256(f"{a.seed}/{key}".encode()).digest()[:4], "little"
    )
    try:
        pts = np.asarray(sample_points(src, a.samples, seed), dtype=np.float64)
    except Exception as exc:
        raise ValueError(f"Cannot sample GT {key}: {exc}") from exc
    if pts.shape != (a.samples, 3) or not np.isfinite(pts).all():
        raise ValueError(f"Invalid surface points for {key}")
    span = np.ptp(pts, axis=0).max()
    if not np.isfinite(span) or span <= 0:
        raise ValueError(f"Degenerate surface for {key}")
    return (pts - 0.5 * (pts.max(axis=0) + pts.min(axis=0))) / span


def _compute(rows, a):
    from scipy.spatial import cKDTree

    clouds = [cKDTree(_sample(src, key, a)) for key, _, src in rows]
    mat = np.zeros((len(rows), len(rows)), np.float32)
    for i, x in enumerate(clouds):
        for j in range(i):
            y = clouds[j]
            mat[i, j] = mat[j, i] = (
                np.square(x.query(y.data)[0]).mean()
                + np.square(y.query(x.data)[0]).mean()
            )
    return mat


def _block(a, syn, rows, versions, test, files):
    spec = json.dumps(
        ["v18-squared-cd-isotropic-2", versions, test, a.samples, a.seed, files]
    )
    digest = hashlib.sha256(spec.encode()).hexdigest()
    root = Path(a.cache_dir) / "v18_geometry"
    path = root / f"{syn}-{digest}.npz"
    if path.is_file():
        with np.load(str(path), allow_pickle=False) as saved:
            mat = saved["cd"]
            if (
                str(saved["spec"]) != spec
                or mat.shape != (len(rows), len(rows))
                or mat.dtype != np.float32
                or not np.isfinite(mat).all()
                or (mat < 0).any()
                or mat.diagonal().any()
                or not np.array_equal(mat, mat.T)
                or str(saved["checksum"]) != hashlib.sha256(mat.tobytes()).hexdigest()
            ):
                raise ValueError(f"Invalid geometry cache: {path}")
        return mat
    print(
        f"[V18 GT] {syn} | sampling {len(rows)} GT meshes × {a.samples} points",
        flush=True,
    )
    mat = _compute(rows, a)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / path.name
        np.savez(
            staged,
            cd=mat,
            spec=spec,
            checksum=hashlib.sha256(mat.tobytes()).hexdigest(),
        )
        staged.replace(path)
    return mat


def geometry(a, keys, *, test=False):
    """CPU fp32 symmetric squared Chamfer (sum, no x100), +inf across classes.

    A split may be a strict subset. Sorted block keys make caches invariant
    to input permutation while the return matrix always follows caller order.
    """
    _check_split(a, keys, test)
    with ExitStack() as stack:
        blocks, versions = _verified_sources(a, keys, stack, test=test)
        matrix = np.full((len(keys), len(keys)), np.inf, np.float32)
        for syn, (rows, files) in blocks.items():
            idx = [i for _, i, _ in rows]
            matrix[np.ix_(idx, idx)] = _block(a, syn, rows, versions, test, files)
    return torch.from_numpy(matrix)
