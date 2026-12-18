"""fMRI-Shape file conventions, input loading and targets for fMRI-Prism.

Use prism.py prep for PRISM or prism.py a11-prep for TRELLIS SLat. DINO extraction accepts an
initialized pipeline so the CPU steps do not require a TRELLIS install.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict, deque
from contextlib import contextmanager
from functools import lru_cache, partial
from multiprocessing import Pool
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np

# region Object IDs, labels and fMRI time points


FRAMES = tuple(range(2, 8))


# OpenCLIP target names differ from the generation prompts for two categories.
CLASSES = {
    "02691156": "airplane",
    "02828884": "bench",
    "02933112": "cabinet",
    "02958343": "car",
    "03001627": "chair",
    "03211117": "display",
    "03636649": "lamp",
    "03691459": "loudspeaker",
    "04090263": "rifle",
    "04256520": "sofa",
    "04379243": "table",
    "04401088": "telephone",
    "04530566": "watercraft",
}
SYN = sorted(CLASSES)

CATEGORIES = {**CLASSES, "03211117": "monitor", "04530566": "boat"}


def category_prompt(synset):
    category = CATEGORIES.get(synset, synset)
    article = "an" if category.startswith(tuple("aeiou")) else "a"
    return f"{article} {category}"


def is_component(value):
    return bool(value) and value not in (".", "..") and not any(c in value for c in "/\\:")


def subject_folder(branch, fmri_sub, perceptive, film_off):
    """Use the same subject folder for prediction, generation and evaluation."""
    name = f"{fmri_sub}_as{branch[-2:]}" if fmri_sub else branch
    suffix = "_filmoff" if film_off else ""
    return f"{name}_{perceptive}{suffix}"


def read_items(path):
    keys = path.read_text(encoding="utf-8").split()
    if not keys:
        raise ValueError(f"Empty object list at {path}")
    uids = set()
    for key in keys:
        parts = key.split("/")
        if len(parts) != 2 or not all(is_component(part) for part in parts):
            raise ValueError(f"Expected synset/uid in {path}, got {key!r}")
        if parts[1] in uids:
            raise ValueError(f"Duplicate object UID in {path}: {parts[1]}")
        uids.add(parts[1])
    return keys


def read_keys(data_root, split):
    return read_items(data_root / "annotations" / f"core_{split}_list.txt")


def read_uids(path):
    """Read an ordered subset with one full UID per line."""
    seen = set()
    uids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        uid = line.strip()
        if not uid:
            continue
        if not is_component(uid) or len(uid.split()) != 1:
            raise ValueError(f"Expected one UID per line in {path}, got {uid!r}")
        if uid in seen:
            raise ValueError(f"Duplicate UID {uid!r} in {path}")
        seen.add(uid)
        uids.append(uid)
    if not uids:
        raise ValueError(f"Empty UID list at {path}")
    return uids


def _exclude_test(data_root, uids):
    test = {key.split("/")[1] for key in read_keys(data_root, "test")}
    overlap = test.intersection(uids)
    if overlap:
        raise ValueError(f"Unexpected test UID in training data: {min(overlap)}")


def slat_splits(args, *, require_latents=True):
    """Resolve explicit A11 lists or hold out a seeded fraction within each synset."""
    categories = {uid: syn for syn, uid in (key.split("/") for key in read_items(args.annotation))}
    if (args.train_list is None) != (args.val_list is None):
        raise ValueError("Provide both train_list and val_list or set both to null.")
    if args.train_list is not None:
        train, val = read_uids(args.train_list), read_uids(args.val_list)
        overlap = set(train).intersection(val)
        if overlap:
            raise ValueError(f"Train and validation UIDs overlap: {min(overlap)}")
    else:
        if not 0 < args.val_fraction < 1:
            raise ValueError("val_fraction must be between 0 and 1.")
        rng = np.random.default_rng(args.seed)
        train, val = [], []
        for syn in sorted(set(categories.values())):
            group = sorted(uid for uid in categories if categories[uid] == syn)
            rng.shuffle(group)
            n = min(len(group) - 1, max(1, round(len(group) * args.val_fraction)))
            train.extend(group[n:])
            val.extend(group[:n])
        if not val:
            raise ValueError("Stratified validation requires two or more UIDs in a category.")
    _exclude_test(args.data_root, train + val)
    for uid in train + val:
        if uid not in categories:
            raise ValueError(f"UID {uid!r} missing from {args.annotation}")
        if categories[uid] not in CATEGORIES:
            raise ValueError(f"Unknown A11 category for {uid}: {categories[uid]}")
    if require_latents:
        missing = [uid for uid in train + val if not (args.latents / f"{uid}.npz").is_file()]
        if missing:
            uid = missing[0]
            hint = ""
            for folder in (args.latents.parent / "latents", args.latents / "latents"):
                if (folder / f"{uid}.npz").is_file():
                    hint = f" Found a candidate in {folder}. Check a11.latents."
                    break
            raise FileNotFoundError(
                f"Missing SLat file: {args.latents / (uid + '.npz')} ({categories[uid]}/{uid}). "
                f"Missing {len(missing)}/{len(train) + len(val)}.{hint} "
                "Check a11.latents or run python prism.py a11-prep --check-files."
            )
    return train, val, categories


def load_slat(path, channels=None):
    """Load a single unnormalized TRELLIS SLat on the 64³ grid."""
    try:
        with np.load(path, allow_pickle=False) as data:
            coords, feats = data["coords"], data["feats"]
    except (BadZipFile, EOFError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid SLat archive {path}: {exc}") from exc
    if (
        coords.ndim != 2
        or coords.shape[1] != 3
        or not len(coords)
        or coords.dtype.kind not in "iuf"
        or not np.isfinite(coords).all()
        or coords.min() < 0
        or coords.max() >= 64
        or (coords.dtype.kind == "f" and np.any(coords != np.floor(coords)))
    ):
        raise ValueError(f"{path}: expected nonempty integer coords [N,3] in [0,64)")
    if channels is None:
        channels = feats.shape[1] if feats.ndim == 2 else 0
    if channels < 1 or feats.shape != (len(coords), channels) or feats.dtype.kind not in "iuf":
        raise ValueError(
            f"{path}: expected real feats [{len(coords)},{channels}], got {feats.shape}"
        )
    with np.errstate(over="ignore"):
        feats = feats.astype(np.float32, copy=False)
    if not np.isfinite(feats).all():
        raise ValueError(f"Non-finite SLat features in {path}")
    return coords.astype(np.int32, copy=False), feats


def check_slat_files(args):
    """CPU preflight before loading the TRELLIS text model."""
    train, val, categories = slat_splits(args)
    channels = None
    counts = []
    for uid in train + val:
        coords, feats = load_slat(args.latents / f"{uid}.npz", channels)
        channels = feats.shape[1]
        counts.append(len(coords))
    return {
        "train": len(train),
        "validation": len(val),
        "categories": len({categories[u] for u in train}),
        "channels": channels,
        "min_coords": min(counts),
        "max_coords": max(counts),
    }


def load_fmri(root, subject, key):
    import torch

    path = root / subject / "npy_data" / f"{key}.npy"
    data = np.load(path)
    if data.ndim != 3 or data.shape[0] <= FRAMES[-1] or data.shape[1:] != (256, 256):
        raise ValueError(f"{path} must have shape [T,256,256] with T >= 8, found {data.shape}")
    return torch.from_numpy(data[list(FRAMES)].astype(np.float32, copy=False))


# endregion


# region ShapeNet paths shared by evaluation and A11


def shapenet_uids(uid):
    """Only ShapeNet IDs can have leading zeroes omitted in fMRI-Shape."""
    yield uid
    if 30 <= len(uid) <= 32 and all(c in "0123456789abcdefABCDEF" for c in uid):
        number = uid.lstrip("0") or "0"
        for length in (32, 31, 30):
            candidate = number.zfill(length)
            if candidate != uid and len(candidate) == length:
                yield candidate


def index_shapenet_zip(archive, synset):
    """Index OBJ members without extracting a ShapeNet category ZIP to disk."""
    index = {}
    for entry in archive.infolist():
        parts = entry.filename.replace("\\", "/").strip("/").split("/")
        if len(parts) < 3 or parts[-2:] != ["models", "model_normalized.obj"]:
            continue
        if "__MACOSX" in parts or ".." in parts:
            continue
        if len(parts) >= 4 and len(parts[-4]) == 8 and parts[-4].isdigit() and parts[-4] != synset:
            continue
        key = parts[-3]
        if key in index:
            raise ValueError(f"Ambiguous ShapeNet member {key} in {archive.filename}")
        index[key] = entry
    return index


# endregion


# region A11 ground-truth structured latents


def _slat_log(message):
    print(f"[A11-PREP] {message}", file=sys.stderr, flush=True)


@contextmanager
def _slat_sources(root, synset, uids):
    """Keep at most one category ZIP open. Only index material files when requested."""
    sources = {}
    for uid in uids:
        for key in shapenet_uids(uid):
            for base in (root / synset, root):
                obj = base / key / "models" / "model_normalized.obj"
                if obj.is_file():
                    sources[uid] = obj
                    break
            if uid in sources:
                break
    path = root / f"{synset}.zip"
    if len(sources) == len(uids) or not path.is_file():
        yield sources, None
        return
    try:
        with ZipFile(path) as archive:
            index = index_shapenet_zip(archive, synset)
            for uid in uids:
                if uid in sources:
                    continue
                for key in shapenet_uids(uid):
                    if key in index:
                        sources[uid] = index[key].filename.replace("\\", "/")
                        break
            yield sources, archive
    except BadZipFile as exc:
        raise ValueError(f"Invalid ShapeNet ZIP: {path}") from exc


def _slat_assets(archive, sources):
    """Group OBJ, MTL and textures by the full object prefix in a single pass."""
    groups = {src.rsplit("/", 2)[0]: [] for src in sources.values() if isinstance(src, str)}
    if groups:
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            parts = entry.filename.replace("\\", "/").split("/")
            if ".." in parts or "__MACOSX" in parts:
                continue
            for i in range(1, len(parts)):
                key = "/".join(parts[:i])
                if key in groups:
                    groups[key].append((entry, parts[i:]))
                    break
    return groups


def _slat_obj(src, archive, assets, tmp):
    if isinstance(src, Path):
        return src.resolve()
    root = tmp / "asset"
    for entry, parts in assets[src.rsplit("/", 2)[0]]:
        if not all(is_component(p) for p in parts):
            raise ValueError(f"Invalid ZIP asset path: {entry.filename}")
        target = root.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(entry) as stream, target.open("xb") as out:
            copyfileobj(stream, out)
    return root / "models" / "model_normalized.obj"


def _slat_jobs(args):
    train, val, categories = slat_splits(args, require_latents=False)
    selected = train + val
    if args.uid:
        if args.uid not in selected:
            raise ValueError(f"UID is not in the A11 train/validation split: {args.uid}")
        selected = [args.uid]
    _slat_log(f"학습 {len(train)} | 검증 {len(val)} | 대상 {len(selected)} | {args.latents}")
    pending = []
    for uid in selected:
        path = args.latents / f"{uid}.npz"
        if path.is_file():
            load_slat(path, 8)
        else:
            pending.append(uid)
    jobs = defaultdict(list)
    for uid in pending[: args.limit or None]:
        jobs[categories[uid]].append(uid)
    _slat_log(
        f"기존 {len(selected) - len(pending)} | 누락 {len(pending)} | 이번 생성 대상 {sum(map(len, jobs.values()))}"
    )
    if jobs and not args.gt_mesh:
        raise ValueError("Set paths.gt_mesh or pass --gt-mesh pointing to ShapeNetCore.")
    missing = []
    for synset, uids in jobs.items():
        with _slat_sources(args.gt_mesh, synset, uids) as (sources, _):
            absent = [u for u in uids if u not in sources]
            _slat_log(
                f"{synset} | GT OBJ {len(sources)}/{len(uids)}"
                + (f" | 첫 누락 {absent[0]}" if absent else "")
            )
            if absent:
                missing.append(f"{synset}.zip ({len(absent)})")
    if missing:
        raise FileNotFoundError(
            f"Missing GT meshes under {args.gt_mesh}: {', '.join(missing)}. "
            "Check category archives or <synset>/<uid>/models/model_normalized.obj."
        )
    return jobs


def prepare_slat(args):
    """Build only missing targets. Never modify an existing .npz or the train/test split."""
    from shutil import which
    from time import perf_counter

    jobs = _slat_jobs(args)
    total = sum(map(len, jobs.values()))
    if args.check_data or not total:
        _slat_log("파일 확인 완료")
        return
    blender = which(os.path.expanduser(args.blender or "blender"))
    if not blender:
        raise FileNotFoundError("Blender 4.2+ required. Set a11.prep.blender or --blender.")
    args.latents.mkdir(parents=True, exist_ok=True)
    try:
        models = _slat_models(args)
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"Missing {exc.name} in {sys.executable}. Check trellis.python and its dependencies."
        ) from exc
    done = 0
    for synset, uids in jobs.items():
        with _slat_sources(args.gt_mesh, synset, uids) as (sources, archive):
            assets = _slat_assets(archive, sources)
            for uid in uids:
                start = perf_counter()
                label = f"{done + 1}/{total} | {synset}/{uid}"
                _slat_log(f"{label} | Blender 렌더링 시작 ({args.views}뷰)")
                dest = args.latents / f"{uid}.npz"
                with TemporaryDirectory(prefix=".a11-", dir=args.latents) as work:
                    tmp = Path(work).resolve()
                    obj = _slat_obj(sources[uid], archive, assets, tmp)
                    _run_slat_blender(blender, obj, uid, tmp, args)
                    _slat_log(f"{label} | 복셀화 및 DINOv2 특징 추출")
                    idx, feats = _encode_slat(tmp, args.batch_size, *models)
                    output = tmp / "slat.npz"
                    np.savez_compressed(output, coords=idx, feats=feats)
                    load_slat(output, 8)
                    # Commit a fully validated file, even when multiple workers overlap.
                    os.link(output, dest)
                done += 1
                _slat_log(
                    f"{label} | 저장 완료 {dest} | {len(idx)}점 | {perf_counter() - start:.1f}초"
                )
    _slat_log(f"생성 완료 {done}/{total} | python prism.py a11-train --check-data")


def _run_slat_blender(blender, obj, uid, tmp, args):
    import subprocess

    cmd = [
        blender,
        "-b",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "-P",
        str(Path(__file__).resolve()),
        "--",
        "--slat-render",
        str(obj),
        uid,
        str(tmp),
        str(args.views),
        str(args.resolution),
        str(args.samples),
    ]
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    tail = deque(maxlen=30)
    with subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    ) as result:
        for line in result.stdout:
            tail.append(line)
            if line.startswith("[A11-RENDER]"):
                print(line, end="", file=sys.stderr, flush=True)
    if result.returncode or not (tmp / "cameras.npy").is_file():
        raise ValueError(
            f"Blender failed on {uid} (exit {result.returncode}):\n{''.join(tail)[-1800:]}"
        )


def _slat_render(obj, uid, folder, views, resolution, samples):
    """Entry point for Blender's own Python. B-0 camera/lighting and Z-up mesh."""
    import math
    import zlib

    import _cycles
    import bpy
    from mathutils import Matrix, Vector

    tmp = Path(folder)
    views, resolution, samples = int(views), int(resolution), int(samples)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.cycles.samples = samples
    scene.cycles.diffuse_bounces = scene.cycles.glossy_bounces = 1
    scene.cycles.transparent_max_bounces = scene.cycles.transmission_bounces = 3
    scene.cycles.use_denoising = getattr(_cycles, "with_openimagedenoise", True)
    scene.render.use_persistent_data = True
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        cuda = [dev for dev in prefs.devices if dev.type == "CUDA"]
    except (TypeError, RuntimeError):
        cuda = []
    if cuda:
        for dev in prefs.devices:
            dev.use = dev.type == "CUDA"
        scene.cycles.device = "GPU"
    print(f"[A11-RENDER] {scene.cycles.device} | denoise={scene.cycles.use_denoising}", flush=True)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.ops.wm.obj_import(filepath=obj)
    meshes = [o for o in scene.objects if o.type == "MESH"]
    if not meshes:
        raise ValueError(f"Empty OBJ: {obj}")
    bounds = np.array([o.matrix_world @ Vector(corner) for o in meshes for corner in o.bound_box])
    extent = np.ptp(bounds, axis=0).max()
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError(f"Invalid mesh extent: {obj}")
    center = Vector((bounds.min(0) + bounds.max(0)) * 0.5)
    transform = Matrix.Scale(float(1 / extent), 4) @ Matrix.Translation(-center)
    for mesh in meshes:
        mesh.matrix_world = transform @ mesh.matrix_world
    bpy.context.view_layer.update()
    bpy.ops.wm.ply_export(
        filepath=str(tmp / "mesh.ply"),
        export_triangulated_mesh=True,
        export_uv=False,
        export_normals=False,
        export_colors="NONE",
        forward_axis="Y",
        up_axis="Z",
    )
    for name, kind, energy, xyz in (
        ("Key", "POINT", 1000, (4, 1, 6)),
        ("Top", "AREA", 10000, (0, 0, 10)),
        ("Bottom", "AREA", 1000, (0, 0, -10)),
    ):
        lamp = bpy.data.objects.new(name, bpy.data.lights.new(name, kind))
        scene.collection.objects.link(lamp)
        lamp.location = xyz
        lamp.data.energy = energy
        if name == "Top":
            lamp.scale = (100, 100, 100)
    cam = bpy.data.objects.new("A11Camera", bpy.data.cameras.new("A11Camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.sensor_width = cam.data.sensor_height = 32
    cam.data.lens = 16 / math.tan(math.radians(20))
    offset, az = np.random.default_rng(zlib.crc32(uid.encode())).random(2)
    cameras = []
    for i in range(views):
        # Elevation-remapped Hammersley sphere, keyed by the original annotation UID.
        t = (i + offset) / views
        z = 4 * t - 1 if t < 0.25 else (4 * t - 1) / 3
        bits = format(i, "b")
        yaw = math.tau * (az + int(bits[::-1], 2) / 2 ** len(bits))
        r = math.sqrt(1 - z * z)
        cam.location = (2 * r * math.cos(yaw), 2 * r * math.sin(yaw), 2 * z)
        cam.rotation_euler = (-cam.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(tmp / f"{i:03d}.png")
        bpy.context.view_layer.update()
        bpy.ops.render.render(write_still=True)
        cameras.append(np.array(cam.matrix_world, dtype=np.float32))
        if i == 0 or (i + 1) % 10 == 0 or i + 1 == views:
            print(f"[A11-RENDER] {uid} | {i + 1}/{views}", flush=True)
    np.save(tmp / "cameras.npy", np.stack(cameras))


def _slat_models(args):
    import open3d as o3d
    import torch

    from inference import _trellis_class

    if not torch.cuda.is_available():
        raise ValueError("SLat encoding requires CUDA. Check trellis.python.")
    prefix = args.slat_encoder
    if Path(prefix).is_absolute() or Path(args.model).is_dir() and prefix.startswith(args.model):
        for ext in (".json", ".safetensors"):
            if not Path(prefix + ext).is_file():
                raise FileNotFoundError(
                    f"Missing {prefix + ext}. Set a11.prep.slat_encoder "
                    "to the checkpoint prefix without an extension."
                )
    _trellis_class(args)
    import trellis.models as tm
    from trellis.modules import sparse

    _slat_log(f"SLat 인코더 로딩 | {prefix}")
    encoder = tm.from_pretrained(prefix).eval().cuda()
    _slat_log("DINOv2 ViT-L/14 reg 로딩")
    cache = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    dino = torch.hub.load(
        str(cache) if cache.is_dir() else "facebookresearch/dinov2",
        "dinov2_vitl14_reg",
        source="local" if cache.is_dir() else "github",
        trust_repo=True,
    )
    return o3d, dino.eval().cuda(), sparse, encoder


def _slat_voxels(tmp, o3d):
    mesh = o3d.io.read_triangle_mesh(str(tmp / "mesh.ply"))
    if not mesh.has_triangles():
        raise ValueError("Missing triangles in Blender mesh")
    vertices = np.asarray(mesh.vertices)
    np.clip(vertices, -0.5 + 1e-6, 0.5 - 1e-6, out=vertices)
    voxels = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(
        mesh, voxel_size=1 / 64, min_bound=(-0.5,) * 3, max_bound=(0.5,) * 3
    )
    coords = np.asarray([v.grid_index for v in voxels.get_voxels()], dtype=np.int32)
    if not coords.size or coords.min() < 0 or coords.max() >= 64:
        raise ValueError("Invalid 64³ voxel grid")
    return coords


def _encode_slat(tmp, batch_size, o3d, dino, sparse, encoder):
    """Average projected DINO patch tokens over views, then save the posterior mean."""
    import torch
    from PIL import Image
    from torch.nn import functional as F

    device = next(dino.parameters()).device
    coords = torch.as_tensor(_slat_voxels(tmp, o3d), device=device)
    pos = (coords.float() + 0.5) / 64 - 0.5
    cams = torch.as_tensor(np.load(tmp / "cameras.npy", allow_pickle=False), device=device)
    features = torch.zeros(len(coords), 1024, device=device)
    mean = pos.new_tensor([0.485, 0.456, 0.406])
    std = pos.new_tensor([0.229, 0.224, 0.225])
    with torch.no_grad():
        for start in range(0, len(cams), batch_size):
            batch = cams[start : start + batch_size]
            images = []
            for index in range(start, start + len(batch)):
                with Image.open(tmp / f"{index:03d}.png") as im:
                    rgba = (
                        np.asarray(
                            im.convert("RGBA").resize((518, 518), Image.Resampling.LANCZOS),
                            np.float32,
                        )
                        / 255
                    )
                if not rgba[..., 3].any():
                    raise ValueError(f"Blender returned an empty view {index}")
                images.append(rgba[..., :3] * rgba[..., 3:])
            pixels = torch.as_tensor(np.stack(images), device=device)
            inputs = ((pixels - mean) / std).permute(0, 3, 1, 2).contiguous()
            tokens = dino(inputs, is_training=True)["x_prenorm"][:, 1 + dino.num_register_tokens :]
            patches = tokens.transpose(1, 2).reshape(len(batch), 1024, 37, 37)
            # Blender looks along -Z with Y up. grid_sample uses image Y down.
            local = (pos[None] - batch[:, None, :3, 3]) @ batch[:, :3, :3]
            grid = (
                local[..., :2]
                * pos.new_tensor([1, -1])
                / (-local[..., 2:] * np.tan(np.deg2rad(20.0)))
            )
            samples = F.grid_sample(patches, grid[:, None], mode="bilinear", align_corners=False)
            features.add_(samples[:, :, 0].sum(0).T)
            _slat_log(f"DINOv2 {start + len(batch)}/{len(cams)}뷰")
            del inputs, tokens, patches, samples
        _slat_log(f"SLat 인코딩 | 복셀 {len(coords)}개")
        batch_idx = torch.zeros_like(coords[:, :1])
        st = sparse.SparseTensor(
            feats=(features / len(cams)).half().float(),
            coords=torch.cat((batch_idx, coords), dim=1),
        )
        latent = encoder(st, sample_posterior=False)
        return latent.coords[:, 1:].cpu().numpy(), latent.feats.float().cpu().numpy()


# endregion


# region Stimulus frames and texture descriptors


FRAME_IDS = tuple(round(19.2 * k) for k in range(10))
SIZE = 512


@lru_cache(maxsize=1)
def frequency_masks():
    axis = np.fft.fftfreq(SIZE) * SIZE
    fy, fx = axis[:, None], axis[None, :]
    radius = np.hypot(fy, fx)
    angle = (np.degrees(np.arctan2(fy, fx)) + 180) % 180
    bands = [(radius >= lo) & (radius < hi) for lo, hi in ((4, 16), (16, 48), (48, 160))]
    directions = [
        (angle < 22.5) | (angle >= 157.5),
        (angle >= 22.5) & (angle < 67.5),
        (angle >= 67.5) & (angle < 112.5),
        (angle >= 112.5) & (angle < 157.5),
    ]
    masks = [band & direction for band in bands for direction in directions]
    # Total high-band energy fixes the sign of the first principal component.
    window = np.hanning(SIZE)
    return np.outer(window, window), [*masks, bands[-1]]


def texture(frame):
    import cv2

    mask = frame.min(axis=2) < 235
    if mask.sum() < 500:
        return None
    shape = (SIZE, SIZE)
    frame = cv2.resize(frame, shape, interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask.astype(np.uint8), shape, interpolation=cv2.INTER_NEAREST)
    interior = cv2.erode(mask, np.ones((7, 7), np.uint8)).astype(bool)
    if interior.sum() < 50:
        interior = mask.astype(bool)
    lightness = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) * (100 / 255)
    centered = np.where(interior, lightness - lightness[interior].mean(), 0)
    window, masks = frequency_masks()
    power = np.abs(np.fft.fft2(centered * window)) ** 2
    return np.array([np.log(power[m].mean() + 1e-6) for m in masks])


def extract_stimulus(key, data_root, out, views):
    import cv2

    uid = key.split("/")[1]
    dest = out / "frames" / uid
    dest.mkdir(parents=True, exist_ok=True)
    features = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "stimulus.mp4"
        with (
            ZipFile(data_root / "stimuli.zip") as archive,
            archive.open(f"stimuli/{key}.mp4") as src,
            path.open("wb") as dst,
        ):
            copyfileobj(src, dst)
        cap = cv2.VideoCapture(str(path))
        try:
            for i in range(FRAME_IDS[-1] + 1):
                if not cap.grab():
                    raise ValueError(f"Cannot read {key} frame {i}")
                if i not in FRAME_IDS and i not in views:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode {key} frame {i}")
                if i in views:
                    target = dest / f"{views[i]}.png"
                    if not cv2.imwrite(str(target), frame):
                        raise OSError(f"Cannot write {target}")
                if i in FRAME_IDS:
                    feat = texture(frame)
                    if feat is not None:
                        features.append(feat)
        finally:
            cap.release()
    return np.mean(features, axis=0) if len(features) >= 5 else None


def prepare_frames(data_root, out, *, workers, eval_views, limit=0):
    keys = read_keys(data_root, "train") + read_keys(data_root, "test")
    if limit < 0 or workers < 1 or not keys:
        raise ValueError("Provide a nonempty list, positive worker count and nonnegative limit.")
    if len({k.split("/")[1] for k in keys}) != len(keys):
        raise ValueError("Each object must have a unique UID across both splits.")
    keys = keys[: limit or None]
    views = {32 * i: i for i in range(6 if eval_views else 1)}
    work = partial(extract_stimulus, data_root=data_root, out=out, views=views)
    valid, rows = [], []
    with Pool(workers) as pool:
        for i, (key, row) in enumerate(zip(keys, pool.imap(work, keys)), 1):
            if row is not None:
                valid.append(key)
                rows.append(row)
            else:
                print(f"Insufficient foreground for {key}. Skipping texture target.")
            if i % 100 == 0:
                print(f"Processed {i}/{len(keys)}", flush=True)
    if not rows:
        raise ValueError("No videos had sufficient foreground for texture extraction.")
    values = np.asarray(rows, dtype=np.float32)
    np.savez(out / "texture.npz", keys=valid, tex_ob=values[:, :12], band_hi=values[:, 12])
    print(f"Saved {len(keys) * len(views)} frames and {len(rows)} texture descriptors to {out}")


# endregion


# region Appearance and brightness


def appearance_targets(train, test, features):
    index = {str(key): i for i, key in enumerate(features["keys"])}
    keys = [key for key in train if key in index]
    if not keys:
        raise ValueError("No training objects match the texture descriptors.")
    cats = np.array([key.split("/")[0] for key in keys])
    classes, labels = np.unique(cats, return_inverse=True)
    rows = [index[key] for key in keys]
    texture = features["tex_ob"].astype(np.float64)
    high_band = features["band_hi"][rows].astype(np.float64)

    def class_means(values):
        return np.stack([values[cats == c].mean(axis=0) for c in classes])

    # Remove class means before fitting PCA. Never fit on test objects.
    residual = texture[rows] - class_means(texture[rows])[labels]
    sdt = residual.std(axis=0)
    if np.any(sdt == 0) or not np.all(np.isfinite(sdt)):
        raise ValueError("Insufficient within-class variation in training textures.")
    _, singular, basis = np.linalg.svd(residual / sdt, full_matrices=False)
    if len(singular) < 2 or singular[1] <= np.finfo(float).eps * max(residual.shape) * singular[0]:
        raise ValueError("At least two independent training texture components are required.")

    basis = basis[:2]
    scores = (texture[rows] / sdt) @ basis.T
    centers = class_means(scores)
    scores -= centers[labels]
    high_band -= class_means(high_band)[labels]
    if high_band.std() == 0:
        raise ValueError("The high-frequency band must vary within training categories.")
    if np.corrcoef(scores[:, 0], high_band)[0, 1] < 0:
        basis[0] *= -1
        centers[:, 0] *= -1
        scores[:, 0] *= -1
    sdp = scores.std(axis=0)

    means = dict(zip(classes, centers))
    all_keys = train + test
    app = np.zeros((len(all_keys), 2), np.float32)
    ok = np.zeros(len(all_keys), bool)
    for i, key in enumerate(all_keys):
        category = key.split("/")[0]
        if key in index and category in means:
            app[i] = ((texture[index[key]] / sdt) @ basis.T - means[category]) / sdp
            ok[i] = True
    return {
        "keys": np.asarray(all_keys),
        "app": app,
        "ok": ok,
        "Vt": basis,
        "sdt": sdt,
        "sdp": sdp,
        "cm": centers,
        "cl": classes,
    }


def prepare_appearance(data_root, features_path, out):
    with np.load(features_path) as features:
        result = appearance_targets(
            read_keys(data_root, "train"), read_keys(data_root, "test"), features
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **result)
    print(f"Saved {result['ok'].sum()}/{len(result['keys'])} appearance targets to {out}")


def stimulus_foreground(path, threshold=235):
    from PIL import Image

    if not 0 < threshold <= 255:
        raise ValueError("Stimulus threshold must be in (0,255].")
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    rgb = rgb[rgb.min(axis=2) < threshold]
    if not len(rgb):
        raise ValueError(f"No foreground found in {path}")
    return rgb


def target_brightness(data_root, frames, view=0, threshold=235):
    """A12 target in 8-bit RGB units, weighting each training object equally."""
    uids = [key.split("/")[1] for key in read_keys(data_root, "train")]
    if (data_root / "annotations/core_test_list.txt").exists():
        _exclude_test(data_root, uids)
    values = [stimulus_foreground(frames / uid / f"{view}.png", threshold).mean() for uid in uids]
    return float(np.mean(values))


def object_lightness(path):
    rgb = stimulus_foreground(path) / 255
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    y = linear @ np.array([0.2126, 0.7152, 0.0722])
    return float(np.mean(np.where(y > 216 / 24389, 116 * np.cbrt(y) - 16, y * 24389 / 27)))


def prepare_brightness(args):
    train = [k.split("/")[1] for k in read_keys(args.data_root, "train")]
    refs = json.loads(args.render_luma.read_text(encoding="utf-8"))
    light = {uid: object_lightness(args.frames / uid / "0.png") for uid in train}
    fit = [uid for uid in refs if uid in light]
    x = np.array([light[uid] for uid in fit])
    y = np.array([refs[uid] for uid in fit], dtype=float)
    if len(fit) < 2 or x.std() == 0 or y.std() == 0 or not np.isfinite(y).all():
        raise ValueError(
            "Provide at least two matching training objects with varied, finite L* values."
        )
    slope, intercept = np.polyfit(x, y, 1)
    render = slope * np.array([light[uid] for uid in train]) + intercept
    mean, sd = render.mean(), render.std()
    if not np.isfinite(sd) or sd <= np.finfo(float).eps * max(1, abs(mean)):
        raise ValueError("Degenerate brightness calibration.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        keys=train,
        bri=((render - mean) / sd).astype(np.float32),
        ok=np.ones(len(train), bool),
    )
    if args.stats:
        stats = {
            "fit_n": len(fit),
            "slope": round(float(slope), 4),
            "intercept": round(float(intercept), 3),
            "r": round(float(np.corrcoef(x, y)[0, 1]), 4),
            "train_mean": round(float(mean), 3),
            "train_sd": round(float(sd), 3),
        }
        args.stats.parent.mkdir(parents=True, exist_ok=True)
        args.stats.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(train)} brightness targets to {args.out}")


# endregion


# region DINO extraction and target preparation


def extract_targets(pipe, args):
    from PIL import Image

    if getattr(args, "uid_list", None):
        frames = [args.frames / u / f"{args.view}.png" for u in read_uids(args.uid_list)]
    else:
        frames = sorted(args.frames.glob(f"*/{args.view}.png"))
    frames = frames[:args.limit or None]
    if not frames:
        raise FileNotFoundError(f"No <uid>/{args.view}.png files under {args.frames}")
    for i, path in enumerate(frames, 1):
        target = args.out / f"{path.parent.name}.npy"
        if target.exists():
            continue
        rgb = np.asarray(Image.open(path).convert("RGB"))
        alpha = ((rgb.min(2) < args.thr) * 255).astype(np.uint8)
        img = pipe.preprocess_image(Image.fromarray(np.dstack([rgb, alpha])))
        tokens = pipe.get_cond([img])["cond"][0]
        array = tokens.half().cpu().numpy()
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite DINO condition from {path}")
        tmp = target.with_suffix(f".{os.getpid()}.tmp.npy")
        try:
            np.save(tmp, array, allow_pickle=False)
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
        if i == 1 or i % 50 == 0 or i == len(frames):
            print(f"[DINO] {i}/{len(frames)} | {target}", flush=True)
    print("DINO_DONE", len(frames))


def prepare_targets(args):
    """Compute the frame and PCA targets and return the optional DINO worker arguments."""
    # Keep all training objects for PCA, even in a limited DINO test.
    if args.limit < 0:
        raise ValueError("--limit must be non-negative")
    prepare_frames(args.data_root, args.out, workers=args.workers, eval_views=True)
    prepare_appearance(args.data_root, args.out / "texture.npz", args.out / "app_target.npz")
    if args.skip_dino:
        return None
    opts = [
        "dino",
        "--frames",
        args.out / "frames",
        "--out",
        args.out / "dino",
        "--view",
        args.view,
        "--thr",
        args.thr,
        "--model",
        args.model,
        "--limit",
        args.limit,
    ]
    if args.trellis_repo:
        opts.extend(["--trellis_repo", args.trellis_repo])
    return opts


# endregion

if __name__ == "__main__" and "--slat-render" in sys.argv:
    _slat_render(*sys.argv[sys.argv.index("--slat-render") + 1 :])
