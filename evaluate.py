"""Render GLB views for A12 and compute the eight metrics used by evaluate_v4.py.

File checks use the ordered test UIDs directly. Basic mesh and image evaluation
can run without a PyTorch installation or any learned metric weights.
"""

from __future__ import annotations

import hashlib
import io
import math
import sys
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile, ZipFile

import numpy as np

from preprocess import index_shapenet_zip, shapenet_uids

# Keep file checks and basic metrics available on machines without PyTorch.
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    import torch.nn.functional as F
    from torch import nn


# region Rendering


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
    if torch is None or not torch.cuda.is_available():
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


# region Mesh and image metrics


def _duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _log(args, stage, message):
    """Send progress to stderr so report output stays separate."""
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
                    f"first {absent[0]}."
                )
        if errors:
            raise FileNotFoundError(
                " ".join(errors) + " Run evaluate_v4.py --check-files to list missing IDs."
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


def nway_trials(predicted, positive, n_way, trials, seed):
    rng = np.random.default_rng(seed)
    negatives = np.delete(np.arange(len(predicted)), positive)
    wins = 0
    for _ in range(trials):
        others = rng.choice(negatives, size=n_way - 1, replace=False)
        wins += int(predicted[positive] >= predicted[others].max())
    return wins / trials


def _load_pointnet(args):
    if torch is None:
        raise ImportError("Full evaluation requires PyTorch. Use --basic for CPU metrics.")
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
        # Keep Torch Hub download messages with the progress logs.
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
            raise ValueError(" ".join(failures) + " Run evaluate_v4.py --check-files for details.")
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


# endregion
