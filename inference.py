"""Standalone DINOv2 targets and TRELLIS generation from predicted C, C-2 or C+D tokens."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

from preprocess import extract_targets, read_uids
from train.g33_feat import TOKEN_SHAPE
from train.generation import _read_glb
from train.run_io import VARIANTS


class DinoConditioner:
    """ViT-L/14 with registers, the image conditioner in TRELLIS-image-large.

    Extract training targets without loading TRELLIS or any 3D model.
    """

    def __init__(self, device):
        self.device = torch.device(device)
        self.background = None
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError(
                f"{device} is unavailable. Check PyTorch or run dino with --device cpu."
            )
        cache = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
        local = (cache / "hubconf.py").is_file()
        # DINO's optional xFormers kernels do not support CPU attention.
        if self.device.type == "cpu":
            os.environ.setdefault("XFORMERS_DISABLED", "1")
        self.encoder = (
            torch.hub.load(
                str(cache) if local else "facebookresearch/dinov2",
                "dinov2_vitl14_reg",
                source="local" if local else "github",
                pretrained=True,
            )
            .to(self.device)
            .eval()
        )
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(3, 1, 1)

    def preprocess_image(self, rgba):
        """Use the supplied mask, 20% padding and a black background at 518 px."""
        from PIL import Image

        if rgba.getchannel("A").getextrema()[0] == 255:
            # An opaque input has no background mask. Match TRELLIS's rembg path.
            try:
                import rembg
            except ModuleNotFoundError as exc:
                if exc.name != "rembg":
                    raise
                raise ValueError(
                    "A DINO frame is fully opaque. Check preprocessing.thr or install rembg "
                    "with an ONNX runtime in the current Python environment."
                ) from exc
            rgb = rgba.convert("RGB")
            if max(rgb.size) > 1024:
                ratio = 1024 / max(rgb.size)
                rgb = rgb.resize(tuple(int(n * ratio) for n in rgb.size), Image.Resampling.LANCZOS)
            if self.background is None:
                self.background = rembg.new_session("u2net")
            rgba = rembg.remove(rgb, session=self.background)
        mask = rgba.getchannel("A").point(lambda value: 255 if value > 204 else 0)
        box = mask.getbbox()
        if box is None:
            raise ValueError("No foreground for DINO. Check the frame and preprocessing.thr.")
        left, top, right, bottom = box
        width, height = right - left - 1, bottom - top - 1
        radius = int(1.2 * max(width, height)) // 2
        if radius < 1:
            raise ValueError("DINO foreground is too small. Check the mask.")
        x, y = left + width / 2, top + height / 2
        crop = rgba.crop((x - radius, y - radius, x + radius, y + radius))
        pixels = (
            np.asarray(crop.resize((518, 518), Image.Resampling.LANCZOS), dtype=np.float32) / 255
        )
        rgb = pixels[..., :3] * pixels[..., 3:] * 255
        return Image.fromarray(rgb.astype(np.uint8))

    def get_cond(self, images):
        tensors = [
            torch.from_numpy(np.asarray(im, dtype=np.float32) / 255).permute(2, 0, 1)
            for im in images
        ]
        batch = torch.stack(tensors).to(self.device)
        features = self.encoder((batch - self.mean) / self.std, is_training=True)["x_prenorm"]
        # Include the class token, all four registers and all 37 x 37 patches.
        if tuple(features.shape) != (len(images), *TOKEN_SHAPE):
            raise ValueError(f"Unexpected ViT-L/14-reg token shape {tuple(features.shape)}.")
        return {"cond": torch.nn.functional.layer_norm(features, (1024,))}


def run_dinov2(args):
    """Extract normalized DINOv2 targets with an optional UID subset."""
    if args.limit < 0 or not 0 <= args.view < 6 or not 0 < args.thr <= 255:
        raise ValueError("DINO expects a nonnegative limit, view 0–5 and threshold 1–255.")
    if next(args.frames.glob(f"*/{args.view}.png"), None) is None:
        raise FileNotFoundError(f"No <uid>/{args.view}.png under {args.frames}. Run frames first.")
    print(f"DINOv2 | dinov2_vitl14_reg | {args.device} | {sys.executable}", flush=True)
    with torch.no_grad():
        conditioner = DinoConditioner(args.device)
        args.out.mkdir(parents=True, exist_ok=True)
        extract_targets(conditioner, args)


def _trellis_class(args):
    if args.trellis_repo:
        repo = Path(args.trellis_repo).expanduser().resolve()
        if not (repo / "trellis" / "pipelines" / "__init__.py").is_file():
            raise ValueError(
                f"Missing {repo}/trellis/pipelines/__init__.py. Set trellis.repo to "
                "the microsoft/TRELLIS source root containing trellis/ and setup.sh."
            )
        if str(repo) not in sys.path[:1]:
            sys.path.insert(0, str(repo))
    os.environ.setdefault("SPCONV_ALGO", "native")
    os.environ.setdefault("ATTN_BACKEND", "xformers")
    os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")

    # On SM 12.x, use CUTLASS for xFormers calls that do not specify a kernel.
    if (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 12
        and "xformers"
        in (
            os.environ["ATTN_BACKEND"],
            os.environ["SPARSE_ATTN_BACKEND"],
        )
    ):
        try:
            import xformers.ops as xops
            from xformers.ops import fmha
        except ModuleNotFoundError as exc:
            raise ValueError(
                f"Missing {exc.name} for the xFormers backend in {sys.executable}."
            ) from exc

        attention = xops.memory_efficient_attention

        def cutlass(*inputs, op=None, **kwargs):
            if op is None:
                op = (fmha.cutlass.FwOp, fmha.cutlass.BwOp)
            return attention(*inputs, op=op, **kwargs)

        xops.memory_efficient_attention = fmha.memory_efficient_attention = cutlass

    try:
        from trellis.pipelines import TrellisImageTo3DPipeline
    except ModuleNotFoundError as exc:
        if exc.name in ("trellis", "trellis.pipelines"):
            raise ValueError(
                f"Cannot import {exc.name} in {sys.executable}. Set trellis.repo to the "
                "microsoft/TRELLIS source root and trellis.python to its Python executable."
            ) from exc
        raise ValueError(
            f"TRELLIS needs the missing module {exc.name!r} in {sys.executable}. "
            "Check the dependencies in that environment."
        ) from exc
    except (ImportError, OSError) as exc:
        raise ValueError(f"TRELLIS import failed in {sys.executable}: {exc}") from exc
    return TrellisImageTo3DPipeline


def check_trellis(args):
    """Exercise the real import in the selected interpreter without loading a model."""
    print(f"Python = {sys.executable}")
    print(f"trellis.repo = {args.trellis_repo or 'null (Python import path)'}")
    print(
        f"PyTorch = {torch.__version__}, CUDA available = {torch.cuda.is_available()}", flush=True
    )
    pipeline = _trellis_class(args)
    print(f"Import OK | {pipeline.__name__} | {sys.modules['trellis.pipelines'].__file__}")
    if not torch.cuda.is_available():
        raise ValueError("TRELLIS import succeeded. CUDA is unavailable in this environment.")


def load_pipeline(args):
    if not torch.cuda.is_available():
        raise ValueError("TRELLIS requires CUDA-enabled PyTorch and a compatible GPU.")
    pipeline = _trellis_class(args)

    # Prefer an existing DINOv2 checkout so torch.hub need not resolve its branch online.
    local_dino = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    load = torch.hub.load

    def cached_load(repo_or_dir, model, *inputs, **kwargs):
        if repo_or_dir == "facebookresearch/dinov2" and (local_dino / "hubconf.py").is_file():
            repo_or_dir = str(local_dino)
            kwargs["source"] = "local"
        return load(repo_or_dir, model, *inputs, **kwargs)

    torch.hub.load = cached_load
    try:
        pipe = pipeline.from_pretrained(str(args.model))
    finally:
        torch.hub.load = load
    pipe.cuda()
    return pipe


def _apply_flow_adapter(pipe, args):
    """Merge D once per fresh pipeline. All other variants use the original structure flow."""
    if args.variant not in VARIANTS:
        raise ValueError(f"Unknown generation variant {args.variant!r}. Choose from {VARIANTS}.")
    if args.variant != "cd":
        return
    from train.flow import apply_adapters
    from train.v4_predict import load_decoder

    ckpt = load_decoder(args.weights, args.variant, args.steps)
    flow = ckpt["flow"]
    if flow["model"] != str(args.model):
        raise ValueError(
            f"C+D requires TRELLIS model {flow['model']!r} from {args.weights}, "
            f"received {args.model!r}."
        )
    apply_adapters(
        pipe.models["sparse_structure_flow_model"], ckpt["lora"], flow["rank"], flow["alpha"]
    )


def _tokens(path):
    """Validate the sole conditioning input, including the CLS and register tokens."""
    x = np.load(path, allow_pickle=False)
    if not isinstance(x, np.ndarray) or x.shape != TOKEN_SHAPE or x.dtype.kind != "f":
        raise ValueError(f"Expected a floating-point {TOKEN_SHAPE} token matrix in {path}")
    x = x.astype(np.float32, copy=False)
    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite predicted token in {path}")
    return torch.from_numpy(x).unsqueeze(0)


def _export_mesh(pipe, tokens, target, args):
    from trellis.utils import postprocessing_utils

    # The image pipeline uses the same fMRI-derived tokens for structure and appearance.
    # Match the baseline by resetting the seed for each UID, including on resume.
    with torch.no_grad():
        torch.manual_seed(args.seed)
        cond = {"cond": tokens, "neg_cond": torch.zeros_like(tokens)}
        coords = pipe.sample_sparse_structure(cond, 1)
        slat = pipe.sample_slat(cond, coords)
        result = pipe.decode_slat(slat, ["mesh", "gaussian"])

    # TRELLIS texture baking needs gradients. Keep it outside no_grad().
    glb = postprocessing_utils.to_glb(
        result["gaussian"][0],
        result["mesh"][0],
        simplify=args.simplify,
        texture_size=args.texture_size,
        verbose=False,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.stem}.{os.getpid()}.tmp.glb")
    try:
        glb.export(str(temporary))
        # Publish only complete, self-contained GLBs that A12 can read.
        _read_glb(temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def generation_pipeline(args):
    """Share one lazily adapted pipeline across all subjects of this checkpoint."""
    from functools import cache

    @cache
    def get():
        pipe = load_pipeline(args)
        _apply_flow_adapter(pipe, args)
        return pipe

    return get


def generate_base(args, *, get_pipeline=None):
    """Generate the exact ordered UID list, loading TRELLIS only for unfinished meshes."""
    if args.seed < 0 or not 0 <= args.simplify <= 1 or args.texture_size < 1:
        raise ValueError("Use a nonnegative seed, simplify in [0, 1] and positive texture size.")
    uids = read_uids(args.gen_names)
    for uid in uids:
        source = args.pred / f"{uid}.npy"
        if not source.is_file():
            raise FileNotFoundError(f"Missing predicted tokens: {source}")
    get_pipeline = get_pipeline or generation_pipeline(args)
    for i, uid in enumerate(uids, 1):
        target = args.out / uid / f"{uid}.glb"
        if target.is_file() and target.stat().st_size:
            if not getattr(args, "resume", True):
                raise FileExistsError(f"{target} already exists. Use --resume or a new output.")
            _read_glb(target)
            print(f"[gen {i}/{len(uids)}] Reusing {target}", flush=True)
            continue
        tokens = _tokens(args.pred / f"{uid}.npy")
        pipe = get_pipeline()
        _export_mesh(pipe, tokens.to(getattr(pipe, "device", "cuda")), target, args)
        print(f"[gen {i}/{len(uids)}] {target}", flush=True)
    print(f"GEN_DONE | {len(uids)} objects | {args.out}", flush=True)
    return args.out
