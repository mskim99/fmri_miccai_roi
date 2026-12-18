"""Render and align meshes, then score class, mesh and image predictions.

Use python prism.py score. Heavy metric dependencies are imported only for
the selected metrics. Category evaluation only requires NumPy.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import shutil
import sys
from contextlib import ExitStack, redirect_stdout
from itertools import combinations
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile, ZipFile

import numpy as np

from preprocess import index_shapenet_zip, read_uids, shapenet_uids, stimulus_foreground

# Keep the NumPy-only commands available on machines without PyTorch.
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    import torch.nn.functional as F
    from torch import nn


# region Rendering and GLB rotation


def camera_matrices(views, elevation):
    """Y-up glTF coordinates, 56 degree vertical FOV, camera radius 1.5."""
    near, far = 0.05, 10.0
    f = 1 / math.tan(math.radians(56) / 2)
    projection = np.array(
        [
            [f, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
            [0, 0, -1, 0],
        ]
    )
    el = math.radians(elevation)
    matrices = []
    for index in range(views):
        az = math.radians(360 * index / views + 90)
        z = np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
        x = np.cross([0, 1, 0], z)
        x /= np.linalg.norm(x)
        view = np.eye(4)
        view[:3, :3] = x, np.cross(z, x), z
        view[:3, 3] = -view[:3, :3] @ (1.5 * z)
        matrices.append(projection @ view)
    return np.asarray(matrices, dtype=np.float32)


def render(path, output, context, cameras, resolution):
    import nvdiffrast.torch as dr
    import trimesh
    from PIL import Image

    mesh = trimesh.load(path, force="mesh", process=False)
    material = getattr(mesh.visual, "material", None)
    texture = getattr(material, "baseColorTexture", None)
    if texture is None and getattr(material, "baseColorFactor", None) is not None:
        # Trimesh exposes glTF's linear factor as RGBA bytes. Use a constant texel.
        rgb = np.asarray(material.baseColorFactor[:3], dtype=np.float32) / 255
        srgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
        texture = Image.fromarray(np.round(srgb[None, None, :] * 255).astype(np.uint8))
        uv = np.zeros((len(mesh.vertices), 2), dtype=np.float32)
    elif texture is not None and getattr(mesh.visual, "uv", None) is not None:
        uv = np.asarray(mesh.visual.uv, np.float32).copy()
    else:
        raise ValueError(f"Missing UV map or base color in {path}")

    vertices = np.asarray(mesh.vertices, np.float32)
    lo, hi = vertices.min(0), vertices.max(0)
    vertices = (vertices - (lo + hi) / 2) / (hi - lo).max()
    positions = torch.tensor(np.c_[vertices, np.ones(len(vertices), np.float32)], device="cuda")
    triangles = torch.tensor(np.asarray(mesh.faces, np.int32), device="cuda").contiguous()
    uv[:, 1] = 1 - uv[:, 1]
    uv = torch.tensor(uv, device="cuda").contiguous()[None]
    texture = torch.tensor(np.asarray(texture.convert("RGB"), np.float32) / 255, device="cuda")[
        None
    ]
    output.mkdir(parents=True, exist_ok=True)
    for index, camera in enumerate(cameras):
        clip = (positions @ camera.T)[None]
        rast, _ = dr.rasterize(context, clip, triangles, (resolution, resolution))
        tex_coords, _ = dr.interpolate(uv, rast, triangles)
        color = dr.texture(texture, tex_coords, filter_mode="linear")
        alpha = (rast[..., 3:4] > 0).float()
        rgba = torch.cat([color * alpha, alpha], -1)
        image = dr.antialias(rgba, rast, clip, triangles)[0].flip(0)
        # Convert the antialiased, premultiplied RGB values back to straight alpha for PNG.
        image[..., :3] /= image[..., 3:4].clamp_min(1e-8)
        Image.fromarray((image.clamp(0, 1) * 255).round().byte().cpu().numpy()).save(
            output / f"{index}.png"
        )


def render_views(args):
    if not torch.cuda.is_available():
        raise ValueError("Rendering requires CUDA-enabled PyTorch and nvdiffrast.")
    if args.views < 1 or args.res < 8 or args.res % 8 or not -90 < args.elev < 90:
        raise ValueError(
            "Use positive views, resolution divisible by 8 and elevation inside (-90, 90)."
        )
    files = sorted(f for f in args.glb.glob("*/*.glb") if f.parent.name == f.stem)
    if not files:
        raise ValueError(f"No <uid>/<uid>.glb files under {args.glb}")

    import nvdiffrast.torch as dr

    context = dr.RasterizeCudaContext()
    cameras = torch.tensor(camera_matrices(args.views, args.elev), device="cuda")
    for path in files:
        render(path, args.out / path.stem, context, cameras, args.res)
    print(f"Rendered {len(files)} meshes × {args.views} views in {args.out}")


def apply_yaw(source, target, degrees):
    """Bake a rotation about glTF's Y axis into the mesh, preserving materials."""
    if degrees % 360 == 0:
        shutil.copyfile(source, target)
        return

    import trimesh

    rotation = trimesh.transformations.rotation_matrix(np.deg2rad(degrees), [0, 1, 0])
    scene = trimesh.load(source, force="scene")
    meshes = scene.dump()  # Bake the original scene graph transforms first.
    for mesh in meshes:
        mesh.apply_transform(rotation)
    trimesh.Scene(meshes).export(str(target))


def apply_yaw_folder(args):
    if args.out.resolve() == args.glb.resolve():
        raise ValueError("Use a separate output directory to preserve the input meshes.")

    angles = json.loads(args.sel.read_text(encoding="utf-8"))
    total = missing = 0
    for folder in sorted(args.glb.iterdir()):
        uid = folder.name
        source = folder / f"{uid}.glb"
        if not source.is_file():
            continue
        target = args.out / uid / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        missing += uid not in angles
        apply_yaw(source, target, float(angles.get(uid, {}).get("yaw_fix", 0)))
        total += 1
    if not total:
        raise ValueError(f"No <uid>/<uid>.glb files found under {args.glb}")
    print(f"YAWAPPLY_DONE {total} meshes, {missing} without a yaw estimate copied unchanged")


# endregion


# region PointNet and FPD

# The checkpoint used by evaluate_3d_struct_fmri.py, pinned to its reference revision.
FPD_URL = (
    "https://raw.githubusercontent.com/junzhezhang/shape-inversion/"
    "a1176778330e22546ee81dc01e93c0b1e9e7a37d/evaluation/cls_model_39.pth"
)
FPD_SHA256 = "414afd5fdb58c829cff26b17797b13d20c4466aae8adfbe17aa70728dea3061f"


def pointnet_path(args):
    if args.fpd_checkpoint:
        path = args.fpd_checkpoint.expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"FPD checkpoint missing: {path}. Check evaluation.fpd_checkpoint."
            )
        return path
    path = Path(torch.hub.get_dir()) / "checkpoints" / "cls_model_39.pth"
    if not path.is_file():
        _log(args, "FPD", f"TreeGAN PointNet 다운로드 | {path}")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(
                FPD_URL,
                str(path),
                hash_prefix=FPD_SHA256,
                progress=bool(getattr(args, "log_every", 1)),
            )
        except (OSError, RuntimeError) as exc:
            raise ValueError(
                f"Could not fetch {FPD_URL}. Set evaluation.fpd_checkpoint to "
                f"a local cls_model_39.pth. {exc}"
            ) from exc
    if hashlib.sha256(path.read_bytes()).hexdigest() != FPD_SHA256:
        raise ValueError(
            f"Unexpected PointNet hash at {path}. Use --fpd-checkpoint for a custom model."
        )
    return path


if torch is not None:

    class STN3d(nn.Module):
        """Input spatial transformer used by the original TreeGAN FPD PointNet."""

        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv1d(3, 64, 1)
            self.conv2 = nn.Conv1d(64, 128, 1)
            self.conv3 = nn.Conv1d(128, 1024, 1)
            self.fc1 = nn.Linear(1024, 512)
            self.fc2 = nn.Linear(512, 256)
            self.fc3 = nn.Linear(256, 9)
            self.bn1 = nn.BatchNorm1d(64)
            self.bn2 = nn.BatchNorm1d(128)
            self.bn3 = nn.BatchNorm1d(1024)
            self.bn4 = nn.BatchNorm1d(512)
            self.bn5 = nn.BatchNorm1d(256)

        def forward(self, x):
            batch_size = x.size(0)
            x = F.relu(self.bn1(self.conv1(x)))
            x = F.relu(self.bn2(self.conv2(x)))
            x = F.relu(self.bn3(self.conv3(x)))
            x = torch.max(x, 2, keepdim=True)[0].view(batch_size, 1024)
            x = F.relu(self.bn4(self.fc1(x)))
            x = F.relu(self.bn5(self.fc2(x)))
            x = self.fc3(x)
            identity = (
                torch.eye(3, dtype=x.dtype, device=x.device).reshape(1, 9).repeat(batch_size, 1)
            )
            return (x + identity).view(-1, 3, 3)

    class PointNetFeat(nn.Module):
        def __init__(self):
            super().__init__()
            self.stn = STN3d()
            self.conv1 = nn.Conv1d(3, 64, 1)
            self.conv2 = nn.Conv1d(64, 128, 1)
            self.conv3 = nn.Conv1d(128, 1024, 1)
            self.bn1 = nn.BatchNorm1d(64)
            self.bn2 = nn.BatchNorm1d(128)
            self.bn3 = nn.BatchNorm1d(1024)

        def forward(self, x):
            trans = self.stn(x)
            x = torch.bmm(x.transpose(2, 1), trans).transpose(2, 1)
            x = F.relu(self.bn1(self.conv1(x)))
            x = F.relu(self.bn2(self.conv2(x)))
            x = self.bn3(self.conv3(x))
            return torch.max(x, 2, keepdim=False)[0]

    class PointNetFPD(nn.Module):
        """PointNet classifier returning the concatenated activation used by FPD."""

        def __init__(self, num_classes=16):
            super().__init__()
            self.feat = PointNetFeat()
            self.fc1 = nn.Linear(1024, 512)
            self.fc2 = nn.Linear(512, 256)
            self.fc3 = nn.Linear(256, num_classes)
            self.bn1 = nn.BatchNorm1d(512)
            self.bn2 = nn.BatchNorm1d(256)

        def forward(self, x):
            x1 = self.feat(x)
            x2 = F.relu(self.bn1(self.fc1(x1)))
            x3 = F.relu(self.bn2(self.fc2(x2)))
            logits = self.fc3(x3)
            activation = torch.cat((x1, x2, x3, logits), dim=1)
            return activation

    def _checkpoint_state_dict(checkpoint):
        if isinstance(checkpoint, dict):
            for key in ("state_dict", "model_state_dict", "pointnet", "model"):
                if key in checkpoint and isinstance(checkpoint[key], dict):
                    checkpoint = checkpoint[key]
                    break
        if not isinstance(checkpoint, dict) or not checkpoint:
            raise ValueError("The FPD checkpoint does not contain a state_dict.")

        state_dict = dict(checkpoint)
        for prefix in ("module.", "model.", "pointnet."):
            if state_dict and all(key.startswith(prefix) for key in state_dict):
                state_dict = {key[len(prefix) :]: value for key, value in state_dict.items()}
        return state_dict

    def load_fpd_pointnet(checkpoint_path, device):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state_dict = _checkpoint_state_dict(checkpoint)

        fc3_weight = state_dict.get("fc3.weight")
        if fc3_weight is None or fc3_weight.ndim != 2:
            raise ValueError("Incompatible FPD checkpoint: missing fc3.weight.")
        num_classes = int(fc3_weight.shape[0])
        model = PointNetFPD(num_classes=num_classes)
        model.load_state_dict(state_dict, strict=True)
        return model.to(device).eval()

    def normalize_pointclouds_unit_sphere(pointclouds):
        pointclouds = np.asarray(pointclouds, dtype=np.float32)
        centered = pointclouds - pointclouds.mean(axis=1, keepdims=True)
        radius = np.linalg.norm(centered, axis=2).max(axis=1, keepdims=True)
        if np.any(~np.isfinite(radius)) or np.any(radius <= 0):
            raise ValueError("FPD received a degenerate point cloud.")
        return centered / radius[..., None]

    @torch.no_grad()
    def extract_pointnet_features(model, pointclouds, device, batch_size=32):
        """Extract one global TreeGAN PointNet activation per point cloud."""
        points = torch.as_tensor(pointclouds, dtype=torch.float32)
        features = []
        for start in range(0, len(points), batch_size):
            batch = points[start : start + batch_size].to(device).transpose(1, 2).contiguous()
            activation = model(batch)
            features.append(activation.detach().cpu())
        return torch.cat(features, dim=0)

    def frechet_pointcloud_distance(real_features, generated_features, eps=1e-10):
        """Compute one distribution-level FPD from all GT and predicted objects."""
        real = real_features.double()
        generated = generated_features.double()
        if real.ndim != 2 or generated.ndim != 2 or real.shape[1] != generated.shape[1]:
            raise ValueError("GT and predicted features must be [N, D] with an identical D.")
        if real.shape[0] < 2 or generated.shape[0] < 2:
            raise ValueError("FPD requires at least two GT and two predicted objects.")

        real_mean = real.mean(dim=0)
        generated_mean = generated.mean(dim=0)
        real_scaled = (real - real_mean) / np.sqrt(real.shape[0] - 1)
        generated_scaled = (generated - generated_mean) / np.sqrt(generated.shape[0] - 1)

        # Exact low-rank form of the covariance square-root trace. For the usual
        # case N << D, this replaces a costly D x D eigendecomposition by an
        # N_real x N_generated SVD without changing the Fréchet distance.
        trace_covmean = torch.linalg.svdvals(real_scaled @ generated_scaled.T).sum()
        value = (
            (real_mean - generated_mean).square().sum()
            + real_scaled.square().sum()
            + generated_scaled.square().sum()
            - 2.0 * trace_covmean
        )
        if value < 0 and value > -eps:
            value = value.new_zeros(())
        return float(value.item())


# endregion


# region Category, mesh and image metrics


def _duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _log(args, stage, message):
    """Keep stdout and --output reserved for the final JSON."""
    if getattr(args, "log_every", 1):
        print(f"[{stage}] {message}", file=sys.stderr, flush=True)


def _numbers(row):
    return "  ".join(
        f"{k}={v:.4f}" if isinstance(v, (float, np.floating)) else f"{k}={v}"
        for k, v in row.items()
        if not isinstance(v, dict)
    )


class _Progress:
    """A fresh clock per stage. ETA is for this stage only."""

    def __init__(self, args, stage, count, description):
        self.args = args
        self.stage = stage
        self.count = count
        self.every = getattr(args, "log_every", 1)
        self.start = perf_counter()
        _log(args, stage, f"시작 | {count}개 | {description}")

    def due(self, i):
        return self.every and (i == 1 or i == self.count or i % self.every == 0)

    def step(self, i, uid, message):
        if self.due(i):
            _log(self.args, self.stage, f"{i}/{self.count} | {uid} | {message}")

    def done(self, i, uid, values=None):
        if self.due(i):
            elapsed = perf_counter() - self.start
            eta = elapsed * (self.count - i) / i
            details = f"{_numbers(values)} | " if values else ""
            self.step(
                i,
                uid,
                f"완료 {i / self.count:.1%} | {details}"
                f"경과 {_duration(elapsed)} | ETA {_duration(eta)}",
            )


def load_components(path, uid_list=None):
    with np.load(path, allow_pickle=False) as data:
        return component_scores(data, uid_list)


def component_scores(data, uid_list=None):
    names = data["name"].tolist()
    labels, predictions = data["cls"], data["cls_pred"]
    classes = data["classes"].tolist()
    if not names or labels.shape != (len(names),) or predictions.shape != labels.shape:
        raise ValueError("Expected a label and a prediction per object.")
    if labels.dtype.kind not in "iu" or predictions.dtype.kind not in "iu":
        raise ValueError("Expected integer class indices.")
    if np.any((predictions < 0) | (predictions >= len(classes))):
        raise ValueError("Predicted index outside the class list.")
    if np.any((labels < -1) | (labels >= len(classes))):
        raise ValueError("Invalid ground truth class index.")
    objects = []
    seen = set()
    for name in names:
        synset, uid = name.split("/")
        if not all(part and part not in {".", ".."} and "\\" not in part for part in (synset, uid)):
            raise ValueError(f"Invalid object name {name!r}.")
        if uid in seen:
            raise ValueError(f"Duplicate UID {uid!r}.")
        seen.add(uid)
        objects.append((synset, uid))
    if uid_list is not None:
        requested = read_uids(uid_list)
        missing = set(requested) - seen
        if missing:
            raise ValueError(f"UID missing from components: {min(missing)}")
        index = {uid: i for i, (_, uid) in enumerate(objects)}
        rows = [index[uid] for uid in requested]
        objects = [objects[i] for i in rows]
        labels, predictions = labels[rows], predictions[rows]
    known = labels >= 0
    return objects, {
        "objects": len(objects),
        "known_objects": int(known.sum()),
        "category_accuracy": float((labels[known] == predictions[known]).mean())
        if known.any()
        else None,
    }


def _mesh_file(root, synset, uid):
    for stem in (
        root / uid / uid,
        root / uid,
        root / synset / uid,
        root / synset / uid / "models" / "model_normalized",
        root / synset / uid / uid,
        root / synset / uid / "model",
        root / uid / "models" / "model_normalized",
    ):
        for extension in (".glb", ".obj", ".ply"):
            path = stem.with_suffix(extension)
            if path.is_file():
                return path
    return None


def mesh_path(root, synset, uid):
    path = _mesh_file(root, synset, uid)
    if path is None:
        raise FileNotFoundError(f"No mesh for {synset}/{uid} in {root}")
    return path


def _reference(root, synset, uid, archives, stack, args):
    candidates = list(shapenet_uids(uid))
    for candidate in candidates:
        path = _mesh_file(root, synset, candidate)
        if path:
            return path
    if synset not in archives:
        source = root / f"{synset}.zip"
        if not source.is_file():
            archives[synset] = (None, {})
        else:
            try:
                _log(args, "ZIP", f"{source.name} 목록 읽는 중")
                archive = stack.enter_context(ZipFile(source))
                archives[synset] = archive, index_shapenet_zip(archive, synset)
                _log(args, "ZIP", f"{source.name} | OBJ {len(archives[synset][1]):,}개 확인")
            except BadZipFile as exc:
                raise ValueError(f"Invalid ShapeNet archive: {source}") from exc
    archive, index = archives[synset]
    for candidate in candidates:
        if candidate in index:
            return archive, index[candidate]
    return None


def mesh_inputs(args, objects, stack):
    """Resolve both sides before sampling. Do not change the cohort or its order."""
    archives, pairs = {}, []
    missing = {"pred_mesh": [], "gt_mesh": []}
    _log(
        args,
        "CHECK",
        f"메시 {len(objects)}쌍 확인 시작 | 예측 {args.pred_mesh} | 정답 {args.gt_mesh}",
    )
    for synset, uid in objects:
        pred = _mesh_file(args.pred_mesh, synset, uid)
        gt = _reference(args.gt_mesh, synset, uid, archives, stack, args)
        if pred is None:
            missing["pred_mesh"].append(f"{synset}/{uid}")
        if gt is None:
            missing["gt_mesh"].append(f"{synset}/{uid}")
        elif pred is not None and not isinstance(gt, tuple) and pred.samefile(gt):
            raise ValueError(f"Prediction and reference point to the same file: {pred}")
        pairs.append((pred, gt))
    _log(
        args,
        "CHECK",
        f"메시 확인 완료 | 예측 {len(objects) - len(missing['pred_mesh'])}/{len(objects)}"
        f" | 정답 {len(objects) - len(missing['gt_mesh'])}/{len(objects)}",
    )
    return pairs, missing


def _check_inputs(args, objects, stack, mesh_data=None):
    result = {"objects": len(objects), "ok": True}

    def add(name, root, total, missing):
        result[name] = {
            "root": str(root),
            "found": total - len(missing),
            "total": total,
            "missing": missing,
        }
        if missing:
            result["ok"] = False

    if args.pred_mesh:
        pairs, missing = mesh_data if mesh_data is not None else mesh_inputs(args, objects, stack)
        for key, absent in missing.items():
            add(key, getattr(args, key), len(objects), absent)
        result["gt_mesh"]["zip_members"] = sum(isinstance(gt, tuple) for _, gt in pairs)
    if args.fpd_checkpoint or getattr(args, "auto_fpd", False):
        if args.fpd_checkpoint:
            checkpoint = args.fpd_checkpoint.expanduser()
            add("fpd_checkpoint", checkpoint, 1, [] if checkpoint.is_file() else [str(checkpoint)])
        else:
            result["fpd_checkpoint"] = {"mode": "auto", "name": "cls_model_39.pth"}
        if len(objects) < 2:
            result["ok"] = False
            result["fpd_error"] = "FPD requires at least two objects."
    if args.pred_views:
        dirs = [("pred_views", args.pred_views), ("gt_views", args.gt_views)]
        dirs.extend((f"appearance_{i}", p) for i, p in enumerate(args.appearance_views or []))
        for name, root in dirs:
            _log(args, "CHECK", f"{name} | {root} | {len(objects) * args.views}장 확인 중")
            absent = [
                f"{uid}/{i}.png"
                for _, uid in objects
                for i in range(args.views)
                if not (root / uid / f"{i}.png").is_file()
            ]
            add(name, root, len(objects) * args.views, absent)
            _log(args, "CHECK", f"{name} | 누락 {len(absent)}장")
    return result


def sample_points(path, count, seed):
    import trimesh

    # Flatten the scene with its node transforms, including repeated instances.
    if isinstance(path, tuple):
        archive, member = path
        path = f"{archive.filename}!{member.filename}"
        try:
            data = archive.read(member)
        except BadZipFile as exc:
            raise ValueError(f"Cannot read mesh from {path}") from exc
        mesh = trimesh.load(
            io.BytesIO(data), file_type="obj", force="mesh", process=False, skip_materials=True
        )
    else:
        mesh = trimesh.load(path, force="mesh", process=False)
    if not np.isfinite(mesh.area) or mesh.area <= 0:
        raise ValueError(f"Invalid mesh surface in {path}")
    return trimesh.sample.sample_surface(mesh, count, seed=seed)[0]


def mesh_distances(pred, gt, *, on_cd=None):
    import ot

    def normalize(points):
        return (points - points.min(0)) / (np.ptp(points, axis=0) + 1e-6)

    # Reuse the pairwise distances for both symmetric squared CD and uniform EMD.
    distances = ot.dist(normalize(pred), normalize(gt), metric="euclidean")
    cd = np.square(distances.min(0)).mean() + np.square(distances.min(1)).mean()
    if on_cd is not None:
        on_cd(100 * cd)
    weights = np.full(len(pred), 1.0 / len(pred))
    emd = ot.emd2(weights, weights, distances)
    return 100 * cd, 100 * emd


def evaluate_meshes(args, objects):
    with ExitStack() as stack:
        pairs, missing = mesh_inputs(args, objects, stack)
        errors = []
        for key, absent in missing.items():
            if absent:
                root = getattr(args, key)
                kind = "reference" if key == "gt_mesh" else "predicted"
                state = "" if root.is_dir() else " (directory not found)"
                errors.append(
                    f"{kind} meshes missing {len(absent)}/{len(objects)} under {root}{state}, "
                    f"first {absent[0]}. Check --{key}."
                )
        if errors:
            raise FileNotFoundError(
                " ".join(errors) + " Use score --mesh --check-files to list all missing IDs."
            )
        return _mesh_metrics(args, pairs, objects)


def _mesh_metrics(args, pairs, objects, model=None):
    if args.fpd_checkpoint and model is None:
        model = _load_pointnet(args)
    scores, predictions, references = [], [], []
    progress = _Progress(args, "MESH", len(pairs), f"CD 및 EMD | 메시당 {args.samples:,}점")
    for index, (pred_path, gt_path) in enumerate(pairs):
        i = index + 1
        uid = "/".join(objects[index])
        seed = args.seed + index * 2
        progress.step(i, uid, "예측 및 정답 표면 샘플링 중")
        pred = sample_points(pred_path, args.samples, seed)
        gt = sample_points(gt_path, args.samples, seed + 1)
        progress.step(i, uid, "샘플링 완료 | CD 계산 중")

        def report_cd(value, i=i, uid=uid):
            progress.step(i, uid, f"CD_x100={value:.4f} | EMD 계산 중")

        scores.append(mesh_distances(pred, gt, on_cd=report_cd))
        progress.done(i, uid, {"CD_x100": scores[-1][0], "EMD_x100": scores[-1][1]})
        if model is not None:
            predictions.append(pred)
            references.append(gt)

    cd, emd = np.mean(scores, axis=0)
    result = {"CD_x100": float(cd), "EMD_x100": float(emd)}
    _log(args, "MESH", f"전체 평균 | {_numbers(result)}")
    if model is not None:

        def features(clouds):
            points = normalize_pointclouds_unit_sphere(clouds)
            return extract_pointnet_features(model, points, args.device)

        _log(args, "FPD", "정답 특징 추출 중")
        ref_features = features(references)
        _log(args, "FPD", "예측 특징 추출 중")
        pred_features = features(predictions)
        _log(args, "FPD", "분포 거리 계산 중")
        result["FPD"] = frechet_pointcloud_distance(ref_features, pred_features)
        _log(args, "FPD", f"완료 | FPD={result['FPD']:.4f}")
    return result


def load_rgb(path):
    from PIL import Image

    with Image.open(path) as image:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", image.size, "white")
        background.alpha_composite(rgba)
        return background.convert("RGB")


def render_foreground(path, threshold=127):
    """Read straight RGB from the renderer, without compositing a background."""
    from PIL import Image

    if not 0 <= threshold < 255:
        raise ValueError("Alpha threshold must be in [0,255).")
    with Image.open(path) as image:
        if image.mode != "RGBA":
            raise ValueError(f"Expected an RGBA render at {path}")
        rgba = np.asarray(image)
    rgb = rgba[..., :3][rgba[..., 3] > threshold]
    if not len(rgb):
        raise ValueError(f"No foreground found in {path}")
    return rgb


def render_brightness(path, threshold=127):
    return float(render_foreground(path, threshold).mean())


# sRGB to XYZ, normalized by the D65 reference white for CIELAB.
_XYZ = (
    np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    / np.array([0.95047, 1.0, 1.08883])[:, None]
)


def _color_features(rgb, bins):
    x = rgb / 255.0
    maximum = x.max(axis=1)
    saturation = np.divide(
        maximum - x.min(axis=1), maximum, out=np.zeros_like(maximum), where=maximum > 0
    )
    linear = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    xyz = linear @ _XYZ.T
    d = 6 / 29
    fx, fy, fz = np.where(xyz > d**3, np.cbrt(xyz), xyz / (3 * d**2) + 4 / 29).T
    a, b = 500 * (fx - fy), 200 * (fy - fz)
    # Avoid assigning equal-channel grays to different bins due to matrix rounding.
    a[saturation == 0] = b[saturation == 0] = 0
    mean_lab = np.array([116 * fy.mean() - 16, a.mean(), b.mean()])
    # Normalize per view to avoid weighting a larger foreground more heavily.
    indices = ((np.stack([a, b]) + 128) * (bins / 256)).astype(int).clip(0, bins - 1)
    hist = np.bincount(indices[0] * bins + indices[1], minlength=bins * bins) / len(rgb)
    return mean_lab, hist, saturation.mean(), np.hypot(a, b).mean()


def _js_distance(p, q):
    """Base-2 Jensen–Shannon distance on normalized histograms."""
    midpoint = (p + q) / 2

    def kl(x):
        nonzero = x > 0
        return x[nonzero] @ np.log2(x[nonzero] / midpoint[nonzero])

    return math.sqrt(max(0.0, (kl(p) + kl(q)) / 2))


def evaluate_color(args, objects):
    """Aggregate matched views per object, then weight each UID equally."""
    bins = args.color_bins
    seeds = getattr(args, "appearance_views", None) or []
    if not objects or args.views < 1 or not 2 <= bins <= 256:
        raise ValueError("Color scoring needs objects, positive views and 2–256 bins per axis.")
    if seeds and (len(seeds) < 2 or len({path.resolve() for path in seeds}) != len(seeds)):
        raise ValueError("Provide at least two distinct appearance seed directories.")
    paths = list(dict.fromkeys([args.pred_views, *seeds]))
    pairs = list(combinations([paths.index(path) for path in seeds], 2))
    # Keep running totals by category instead of retaining a histogram per UID.
    totals, spreads = {}, {}
    progress = _Progress(
        args, "COLOR", len(objects), f"객체당 {args.views}뷰 | 외형 시드 {len(seeds)}개"
    )
    for index, (synset, uid) in enumerate(objects, 1):
        progress.step(index, uid, "전경 색상 계산 중")
        if synset not in totals:
            totals[synset] = (np.zeros((len(paths), 4)), np.zeros((len(paths) + 1, bins * bins)))
        metrics, hist = totals[synset]
        if progress.due(index):
            previous = metrics[0, 1:].copy()
        for view in range(args.views):
            filename = f"{view}.png"
            ref = stimulus_foreground(args.gt_views / uid / filename, args.stimulus_threshold)
            gt_lab, gt_hist, _, _ = _color_features(ref, bins)
            hist[-1] += gt_hist
            labs = []
            for i, root in enumerate(paths):
                rgb = render_foreground(root / uid / filename, args.alpha_threshold)
                lab, pred_hist, saturation, chroma = _color_features(rgb, bins)
                labs.append(lab)
                hist[i] += pred_hist
                metrics[i] += (1, saturation, chroma, np.linalg.norm(lab - gt_lab))
            if pairs:
                # Same UID, same camera and shared structure across appearance samples.
                spread = np.mean([np.linalg.norm(labs[i] - labs[j]) for i, j in pairs])
                spreads[synset] = spreads.get(synset, 0.0) + float(spread)
        if progress.due(index):
            sat, chroma, delta = (metrics[0, 1:] - previous) / args.views
            progress.done(index, uid, {"saturation": sat, "chroma": chroma, "delta_e76": delta})

    def summarize(i):
        by_category = {}
        for synset, (metrics, hist) in totals.items():
            n, sat, chroma, error = metrics[i]
            by_category[synset] = {
                "objects": int(n) // args.views,
                "saturation": float(sat / n),
                "chroma": float(chroma / n),
                "delta_e76": float(error / n),
                "js_distance": _js_distance(hist[i] / n, hist[-1] / n),
            }
        return {
            key: sum(row[key] * row["objects"] for row in by_category.values()) / len(objects)
            for key in ("saturation", "chroma", "delta_e76", "js_distance")
        }, by_category

    result, categories = summarize(0)
    result["by_category"] = categories
    if seeds:
        for synset, row in categories.items():
            row["seed_spread"] = spreads[synset] / (args.views * row["objects"])
        result["seed_spread"] = sum(spreads.values()) / (args.views * len(objects))
        rows = [summarize(paths.index(path))[0] for path in seeds]
        result["appearance"] = {
            "pairs": len(pairs),
            "seeds": [{"views": str(path), **row} for path, row in zip(seeds, rows)],
            "mean": {key: float(np.mean([r[key] for r in rows])) for key in rows[0]},
            "std": {key: float(np.std([r[key] for r in rows])) for key in rows[0]},
        }
    _log(args, "COLOR", f"전체 평균 | {_numbers(result)}")
    return result


def nway_trials(predicted, positive, n_way, trials, seed):
    rng = np.random.default_rng(seed)
    negatives = np.delete(np.arange(len(predicted)), positive)
    wins = 0
    for _ in range(trials):
        others = rng.choice(negatives, size=n_way - 1, replace=False)
        wins += int(predicted[positive] >= predicted[others].max())
    return wins / trials


def _load_pointnet(args):
    path = pointnet_path(args)
    _log(args, "FPD", f"PointNet 불러오는 중 | {args.device} | {path}")
    try:
        return load_fpd_pointnet(path, args.device)
    except (RuntimeError, OSError, ValueError) as exc:
        raise ValueError(f"Cannot load TreeGAN PointNet {path} on {args.device}: {exc}") from exc


def _image_models(args):
    classifier = preprocess = perceptual = None

    if args.nway:
        _log(args, "IMAGE", f"N-way ResNet-50 불러오는 중 | {args.device}")
        from torchvision.models import ResNet50_Weights, resnet50

        weights = ResNet50_Weights.IMAGENET1K_V2
        # Torch Hub writes first-download notices to stdout. Keep the JSON parseable.
        with redirect_stdout(sys.stderr):
            classifier = resnet50(weights=weights).to(args.device).eval()
        preprocess = weights.transforms()
    if args.lpips:
        _log(args, "IMAGE", f"LPIPS 불러오는 중 | {args.device}")
        import lpips

        with redirect_stdout(sys.stderr):
            perceptual = lpips.LPIPS(net="alex", verbose=False).to(args.device).eval()
    return classifier, preprocess, perceptual


def evaluate_views(args, objects, models=None):
    _log(
        args,
        "IMAGE",
        f"이미지 평가 준비 | {len(objects)}개 × {args.views}뷰 | 예측 {args.pred_views} | 정답 {args.gt_views}",
    )
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    classifier, preprocess, perceptual = models if models is not None else _image_models(args)
    if args.lpips:
        import torchvision.transforms.functional as tf

    names = ["PSNR", "SSIM"]
    if args.lpips:
        names.append("LPIPS")
    if args.nway:
        names.extend(["2way_top1", "10way_top1"])
    progress = _Progress(args, "IMAGE", len(objects), ", ".join(names))
    values = []
    for index, (_, uid) in enumerate(objects, 1):
        progress.step(index, uid, f"{args.views}뷰 평가 중")
        for i in range(args.views):
            pred = load_rgb(args.pred_views / uid / f"{i}.png")
            gt = load_rgb(args.gt_views / uid / f"{i}.png")
            target, resized = np.array(gt), np.array(pred.resize(gt.size))
            row = {
                "PSNR": peak_signal_noise_ratio(target, resized, data_range=255)
                if not np.array_equal(target, resized)
                else np.inf,
                "SSIM": structural_similarity(target, resized, channel_axis=-1, data_range=255),
            }
            if args.lpips:
                p = tf.resize(
                    tf.to_tensor(pred),
                    [gt.height, gt.width],
                    interpolation=tf.InterpolationMode.BICUBIC,
                    antialias=True,
                )
                pair = torch.stack([tf.to_tensor(gt), p.clamp(0, 1)]).to(args.device) * 2 - 1
                with torch.no_grad():
                    row["LPIPS"] = perceptual(pair[:1], pair[1:]).item()
            if args.nway:
                pair = torch.stack([preprocess(gt), preprocess(pred)]).to(args.device)
                with torch.no_grad():
                    ref, output = classifier(pair).float().softmax(dim=-1).cpu().numpy()
                for j, way in enumerate((2, 10)):
                    seed = args.seed + j * 1_000_003 + len(values) * 9_973
                    row[f"{way}way_top1"] = nway_trials(
                        output, ref.argmax(), way, args.trials, seed
                    )
            values.append(row)
        if progress.due(index):
            views = values[-args.views :]
            progress.done(index, uid, {k: float(np.mean([v[k] for v in views])) for k in names})

    means = {name: float(np.mean([row[name] for row in values])) for name in values[0]}
    if means["PSNR"] == np.inf:
        means["PSNR"] = "Infinity"
    _log(args, "IMAGE", f"전체 평균 | {_numbers(means)}")
    return means


METRIC_COLUMNS = (
    ("2-way↑", "2way_top1", 3),
    ("10-way↑", "10way_top1", 3),
    ("FPD↓", "FPD", 3),
    ("CD↓", "CD_x100", 3),
    ("EMD↓", "EMD_x100", 3),
    ("LPIPS↓", "LPIPS", 3),
    ("PSNR↑", "PSNR", 2),
    ("SSIM↑", "SSIM", 3),
)


def metric_table(path, rows, args=None):
    """Write the table at publication precision. JSON keeps the original numbers."""
    header = ["Methods", *(title for title, _, _ in METRIC_COLUMNS)]
    table = []
    for method, result in rows:
        values = []
        for _, key, decimals in METRIC_COLUMNS:
            v = result.get(key)
            if key == "PSNR" and v == "Infinity":
                values.append("Infinity")
            elif isinstance(v, (int, float)) and math.isfinite(v):
                values.append(f"{v:.{decimals}f}")
            else:
                raise ValueError(f"Incomplete evaluation for {method}: missing or invalid {key}.")
        table.append([method, *values])
    if not table:
        raise ValueError("No scores for the metric table.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(table)
    if args is not None:
        _log(args, "RESULT", " | ".join(header))
        for row in table:
            _log(args, "RESULT", " | ".join(row))
        _log(args, "RESULT", f"CSV 저장 완료 | {path} | CD 및 EMD는 ×100")


def _evaluate_all(args, objects):
    """Validate the full cohort and initialize weights before the expensive EMD loop."""
    with ExitStack() as stack:
        mesh_data = mesh_inputs(args, objects, stack)
        status = _check_inputs(args, objects, stack, mesh_data)
        if not status["ok"]:
            failures = [
                f"{key}: {len(row['missing'])}/{row['total']} missing under {row['root']} "
                f"(first: {row['missing'][0]})"
                for key, row in status.items()
                if isinstance(row, dict) and row.get("missing")
            ]
            if status.get("fpd_error"):
                failures.append(status["fpd_error"])
            raise ValueError(" ".join(failures) + " Run score --all --check-files for details.")
        if args.pred_views.samefile(args.gt_views):
            raise ValueError("Select different predicted and reference view directories.")
        try:
            for package in ("trimesh", "ot", "skimage.metrics", "lpips"):
                __import__(package)
            pointnet = _load_pointnet(args)
            image_models = _image_models(args)
        except (ImportError, OSError, RuntimeError) as exc:
            raise ValueError(
                f"Cannot initialize the eight metrics in {sys.executable}: {exc}. "
                "Check requirements-eval.txt, PyTorch/torchvision, evaluation.device and the model cache."
            ) from exc
        values = _mesh_metrics(args, mesh_data[0], objects, pointnet)
    values.update(evaluate_views(args, objects, image_models))
    return {key: values[key] for _, key, _ in METRIC_COLUMNS}


def evaluate(args):
    start = perf_counter()
    if bool(args.pred_mesh) != bool(args.gt_mesh) or bool(args.pred_views) != bool(args.gt_views):
        raise ValueError("Supply both predicted and reference paths for each modality.")
    if args.fpd_checkpoint and not args.pred_mesh:
        raise ValueError("FPD requires mesh paths.")
    if (args.lpips or args.nway) and not args.pred_views:
        raise ValueError("LPIPS and N-way trials require both view paths.")
    if args.samples < 2 or min(args.views, args.trials) < 1 or args.seed < 0:
        raise ValueError(
            "Use at least two samples, positive views and trials, and a nonnegative seed."
        )

    color = getattr(args, "color", False)
    if color and not args.pred_views:
        raise ValueError("Color scoring requires predicted and reference view paths.")
    if getattr(args, "appearance_views", None) and not color:
        raise ValueError("Appearance seed scoring requires --color.")
    _log(args, "EVAL", f"평가 목록 읽는 중 | {args.components}")
    objects, scores = load_components(args.components, getattr(args, "uid_list", None))
    _log(args, "EVAL", f"목록 확인 완료 | {_numbers(scores)}")
    if getattr(args, "check_files", False):
        with ExitStack() as stack:
            status = _check_inputs(args, objects, stack)
        emit_scores(args, status)
        state = "정상" if status["ok"] else "누락 확인"
        _log(args, "CHECK", f"파일 검사 완료 | {state} | 경과 {_duration(perf_counter() - start)}")
        if not status["ok"]:
            raise SystemExit(1)
        return status
    if getattr(args, "all_metrics", False):
        _log(
            args, "EVAL", f"전체 8개 지표 | {args.method} | {args.trials} trials | seed={args.seed}"
        )
        scores.update(_evaluate_all(args, objects))
    else:
        if args.pred_mesh:
            if args.fpd_checkpoint and len(objects) < 2:
                raise ValueError("FPD requires at least two objects.")
            scores.update(evaluate_meshes(args, objects))
        if args.pred_views and (
            not color or getattr(args, "image", False) or args.lpips or args.nway
        ):
            scores.update(evaluate_views(args, objects))
    if color:
        scores["color"] = evaluate_color(args, objects)
    emit_scores(args, scores)
    _log(
        args, "EVAL", f"평가 완료 | {len(objects)}개 | 총 경과 {_duration(perf_counter() - start)}"
    )
    return scores


def emit_scores(args, scores):
    report = json.dumps(scores, indent=2, allow_nan=False)
    if getattr(args, "output", None):
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
        _log(args, "EVAL", f"JSON 저장 완료 | {args.output}")
    if getattr(args, "csv", None) and not getattr(args, "check_files", False):
        metric_table(args.csv, [(str(args.method), scores)], args)
    print(report, flush=True)
    return scores


# endregion
