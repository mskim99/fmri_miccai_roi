"""Subject prediction, text prompts and TRELLIS 3D reconstruction.

Use python prism.py infer to predict, gen to decode and demo for one object.
Writing prompts from saved components works with NumPy alone.
"""

from __future__ import annotations

import io
import json
import math
import os
import struct
import sys
import warnings
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np

from preprocess import (
    CATEGORIES,
    FRAMES,
    category_prompt,
    extract_targets,
    is_component,
    load_fmri,
    read_items,
    subject_folder,
)

# Keep the NumPy-only commands available on machines without PyTorch.
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None
else:
    from train.model import autocast, build_from_ckpt


# region fMRI predictions


def prediction_folder(args, branch):
    if getattr(args, "prediction_dir", None) is not None:
        return args.prediction_dir
    return args.out / subject_folder(branch, args.fmri_sub, args.perceptive, args.film_off)


if torch is not None:

    @torch.no_grad()
    def predict(model, args, keys, classes, sub, index):
        source = args.fmri_sub or sub
        roi = getattr(model, "match_in", None) == "roi"
        if roi and (source != sub or args.film_off or args.perceptive != "keep"):
            raise ValueError(
                "ROI mode uses each registered subject's own mask and bank. "
                "Use a matching subject, perceptive=keep and film_off=false."
            )
        folder = prediction_folder(args, sub)
        folder.mkdir(parents=True, exist_ok=True)
        if args.save_tokens:
            (folder / "tokens").mkdir(exist_ok=True)
        outputs = {}
        features = {
            "sem": "sem_vec",
            "var": "var_vec",
            "perc": "perc_vec",
            "clip": "sem_clip",
            "app": "app",
            "bri": "bri",
            "zb": "z_B",
            "w_ent": "bank_w_ent_b",
            "w_max": "bank_w_max_b",
        }
        if roi:
            features.update(roi_profile="roi_profile", roi_attn="sem_attn", app_vec="app_vec",
                            roi_weights="roi_weights")
        for start in range(0, len(keys), args.bs):
            batch = keys[start : start + args.bs]
            x = torch.stack([load_fmri(args.data_root, source, key) for key in batch]).to(
                args.device
            )
            frames = torch.tensor(FRAMES, device=args.device).expand(len(x), -1)
            subjects = torch.full((len(x),), index, dtype=torch.long, device=args.device)
            kwargs = {}
            if roi:
                # Even if a custom list mixes splits, never match a known UID to itself.
                kwargs["bank_idx"] = torch.tensor(
                    [model.reference_index.get(k.split("/")[-1], -1) for k in batch],
                    device=args.device, dtype=torch.long,
                )
            with autocast(args.device):
                out = model(x, frames, subjects, perceptive_override=args.perceptive, **kwargs)
            if args.save_tokens:
                tokens = out["cond_tokens"].float().half().cpu().numpy()
                for key, token in zip(batch, tokens):
                    np.save(folder / "tokens" / (key.split("/")[1] + ".npy"), token)
            for dest, src in features.items():
                if src in out:
                    outputs.setdefault(dest, []).append(out[src].float().cpu())
            outputs.setdefault("cls_score", []).append(
                (out["sem_clip"].float() @ model.prototypes.T).cpu()
            )
            if "subj_logit" in out:
                outputs.setdefault("subj_pred", []).append(out["subj_logit"].argmax(-1).cpu())
        result = {k: torch.cat(v).numpy() for k, v in outputs.items()}
        result["cls_pred"] = result["cls_score"].argmax(axis=-1)
        labels = {c: i for i, c in enumerate(classes)}
        truth = np.array([labels.get(k.split("/")[0], -1) for k in keys])
        result = dict(name=np.asarray(keys), cls=truth, classes=np.asarray(classes), **result)
        if roi:
            from train.roi_masks import ROI_NAMES
            result.update(roi_names=np.array(ROI_NAMES), roi_uids=np.array(list(model.reference_index)))
        np.savez(folder / "components.npz", **result)
        known = truth >= 0
        accuracy = (
            f"{(result['cls_pred'][known] == truth[known]).mean():.3f}" if known.any() else "N/A"
        )
        print(
            f"{folder}: {len(keys)} objects, top-1 accuracy {accuracy} over {known.sum()} known labels"
        )
        return folder, result


def infer(args, *, with_prompts=True):
    from evaluate import component_scores

    keys = read_items(args.list or args.data_root / "annotations" / f"core_{args.split}_list.txt")
    if args.names:
        selected = {
            line.split()[-1].split("/")[-1]
            for line in args.names.read_text().splitlines()
            if line.strip()
        }
        keys = [key for key in keys if key.split("/")[1] in selected]
        if not keys:
            raise ValueError("No matching objects in --names")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    subjects, classes = list(ck["subs"]), list(ck["classes"])
    branches = args.subs.split(",") if args.subs else subjects
    if not all(is_component(s) for s in branches) or set(branches) - set(subjects):
        raise ValueError(f"Select a trained branch from {subjects}")
    model = build_from_ckpt(ck, args).to(args.device).eval()
    del ck
    if args.film_off:
        model.use_film = False
    for sub in branches:
        folder, data = predict(model, args, keys, classes, sub, subjects.index(sub))
        if with_prompts:
            _, scores = component_scores(data)
            print(json.dumps(scores, indent=2))
            prompts, details, _ = make_prompts(data, steer=True, k=args.detail_scale)
            save_prompt_json(folder / "prompt_text.json", prompts)
            save_prompt_json(folder / "steer.json", details)


# endregion


# region Appearance prompts and brightness calibration


def calibrated_beta(bri, target_path, curve_path):
    """Map standardized brightness predictions to steering strengths via rendered L*."""
    target = json.loads(target_path.read_text(encoding="utf-8"))
    curve = json.loads(curve_path.read_text(encoding="utf-8"))
    lightness = np.asarray(curve["L"], dtype=float)
    beta = np.asarray(curve["beta"], dtype=float)
    if lightness.ndim != 1 or lightness.shape != beta.shape or len(beta) < 2:
        raise ValueError("Calibration needs 'L' and 'beta' arrays of equal length >= 2.")
    if not np.isfinite([lightness, beta]).all():
        raise ValueError("Non-finite calibration data.")
    predicted = np.asarray(bri, dtype=float) * target["train_sd"] + target["train_mean"]
    order = np.argsort(lightness)
    strengths = np.clip(np.interp(predicted, lightness[order], beta[order]), 0, 1.2)
    return np.array([round(float(value), 4) for value in strengths])


def make_prompts(data, *, steer=False, k=0.5, beta=None):
    """Build per-object prompts and, optionally, detail and brightness steering."""
    names, classes, labels = data["name"], data["classes"], data["cls_pred"]
    if not len(names) or labels.shape != (len(names),) or labels.dtype.kind not in "iu":
        raise ValueError("Expected one predicted class index per object.")
    if np.any((labels < 0) | (labels >= len(classes))):
        raise ValueError("Predicted class index outside 'classes'.")
    if steer or beta is not None:
        if "app" not in data:
            raise ValueError(
                "Appearance steering requires predictions from the appearance head ('app')."
            )
        scores = data["app"][:, 0]
        if scores.shape != labels.shape or not np.isfinite(scores).all():
            raise ValueError("Expected one finite appearance score per object.")
    if beta is not None:
        beta = np.broadcast_to(beta, labels.shape)
        if not np.isfinite(beta).all():
            raise ValueError("Non-finite brightness strength.")

    prompts, details, runs = {}, {}, {}
    for i, name in enumerate(names):
        uid = str(name).rsplit("/", 1)[-1]
        if not uid or uid in prompts:
            raise ValueError(f"Missing or duplicate object ID {uid!r}.")
        synset = str(classes[labels[i]])
        category = CATEGORIES.get(synset, synset)
        prompt = category_prompt(synset)
        prompts[uid] = prompt
        if not steer and beta is None:
            continue
        z = float(scores[i])
        details[uid] = {
            "plus": f"{prompt} with fine surface details and patterns",
            "minus": f"{prompt} with a smooth plain surface",
            "alpha": round(k * float(np.clip(z, -2, 2)), 4),
            "z": round(z, 4),
        }
        if beta is not None:
            runs[uid] = {
                "branches": [
                    {**details[uid], "ortho_to": 1},
                    {
                        "plus": f"a light-colored {category}",
                        "minus": f"a dark-colored {category}",
                        "alpha": float(beta[i]),
                    },
                ]
            }
    return prompts, details, runs


def save_prompt_json(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(values)} entries → {path}")


def write_prompts(args):
    if bool(args.runs) != (args.beta is not None or args.calibration is not None):
        raise ValueError("--runs requires either --beta or --calibration and vice versa.")
    if not np.isfinite(args.k):
        raise ValueError("--k must be finite.")
    if args.tag in ("", ".", "..") or "/" in args.tag or "\\" in args.tag:
        raise ValueError("--tag must be a single directory name.")
    outputs = [path.resolve() for path in (args.out, args.steer, args.runs) if path]
    inputs = {path.resolve() for path in [args.comp, *(args.calibration or [])]}
    if len(set(outputs)) != len(outputs) or inputs.intersection(outputs):
        raise ValueError("Use distinct input and output paths.")
    with np.load(args.comp, allow_pickle=False) as data:
        beta = args.beta
        if args.calibration:
            if "bri" not in data:
                raise ValueError("--calibration requires brightness predictions ('bri').")
            beta = calibrated_beta(data["bri"], *args.calibration)
        prompts, details, runs = make_prompts(data, steer=bool(args.steer), k=args.k, beta=beta)
    for path, values in ((args.out, prompts), (args.steer, details), (args.runs, {args.tag: runs})):
        if path:
            save_prompt_json(path, values)


# endregion


# region Optional standalone DINOv2 targets


class DinoConditioner:
    """ViT-L/14 with registers, the image conditioner in TRELLIS-image-large.

    This adapter is only used for target extraction when explicitly requested.
    It does not instantiate the sparse 3D models or replace the generation pipeline.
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
        if tuple(features.shape) != (len(images), 1374, 1024):
            raise ValueError(f"Unexpected ViT-L/14-reg token shape {tuple(features.shape)}.")
        return {"cond": torch.nn.functional.layer_norm(features, (1024,))}


def run_dinov2(args):
    if next(args.frames.glob(f"*/{args.view}.png"), None) is None:
        raise FileNotFoundError(f"No <uid>/{args.view}.png under {args.frames}. Run prep first.")
    print(f"DINOv2 | dinov2_vitl14_reg | {args.device} | {sys.executable}", flush=True)
    with torch.no_grad():
        conditioner = DinoConditioner(args.device)
        args.out.mkdir(parents=True, exist_ok=True)
        extract_targets(conditioner, args)


# endregion


# region TRELLIS loading, 3D generation and yaw selection


def _trellis_class(args):
    if args.trellis_repo:
        repo = args.trellis_repo.expanduser().resolve()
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
                "microsoft/TRELLIS source root and trellis.python to its Python executable. "
                "For DINO extraction only, use dino --dino-backend dinov2."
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
        if repo_or_dir == "facebookresearch/dinov2" and local_dino.is_dir():
            repo_or_dir = str(local_dino)
            kwargs["source"] = "local"
        return load(repo_or_dir, model, *inputs, **kwargs)

    torch.hub.load = cached_load
    try:
        pipe = pipeline.from_pretrained(args.model)
    finally:
        torch.hub.load = load
    pipe.cuda()
    return pipe


def get_tokens(path):
    tokens = torch.from_numpy(np.load(path)).float().cuda()
    if tokens.ndim == 2:
        tokens = tokens.unsqueeze(0)
    if tokens.ndim != 3 or not len(tokens):
        raise ValueError(f"Expected [tokens, channels] or [views, tokens, channels] in {path}")
    return tokens


def select_yaw(pipe, args):
    from PIL import Image

    files = [p for p in sorted(args.pred.glob("*.npy")) if (args.frames / p.stem).is_dir()]
    results = {}
    for path in files[: args.limit or None]:
        views = [args.frames / path.stem / f"{i}.png" for i in range(args.nview)]
        if any(not view.is_file() for view in views):
            print(f"Skipping {path.stem} because some rendered views are missing.", file=sys.stderr)
            continue
        imgs = [pipe.preprocess_image(Image.open(v).convert("RGBA")) for v in views]
        cond = pipe.get_cond(imgs)["cond"].float()
        # The first predicted view corresponds to the reference stimulus azimuth.
        ref = get_tokens(path)[:1]
        scores = torch.nn.functional.cosine_similarity(cond, ref, dim=-1).mean(-1)
        phi = 360 * int(scores.argmax()) / args.nview
        results[path.stem] = {"phi": phi, "yaw_fix": (-phi) % 360, "score": scores.tolist()}
    if not results:
        raise ValueError("No matching objects with all requested views and predicted tokens.")
    (args.out / "yawsel.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("YAWSEL_DONE", len(results))


def load_text_pipeline(pipe, model):
    from trellis.pipelines import TrellisTextTo3DPipeline

    text = TrellisTextTo3DPipeline.from_pretrained(model)
    text.cuda()
    # Text-conditioned SLat samples are decoded using the image pipeline's decoders.
    for key in ("mean", "std"):
        if not np.allclose(pipe.slat_normalization[key], text.slat_normalization[key]):
            raise ValueError(f"Incompatible image/text SLat {key}")
    decoders = [k for k in pipe.models if k.startswith("slat_decoder") and k in text.models]
    if not decoders:
        raise ValueError("No shared image/text SLat decoders")
    for key in decoders:
        image_state = pipe.models[key].state_dict()
        text_state = text.models[key].state_dict()
        if image_state.keys() != text_state.keys() or any(
            not torch.equal(v, text_state[k]) for k, v in image_state.items()
        ):
            raise ValueError(f"Incompatible image/text decoder {key}")
    return text


def load_structure_weights(pipe, path):
    flow = pipe.models["sparse_structure_flow_model"]
    state = torch.load(path, map_location="cpu", weights_only=True)
    weights = {key.removeprefix("fm."): value for key, value in state.items()}
    if not weights or weights.keys() - flow.state_dict().keys():
        raise ValueError(f"Unexpected sparse structure flow checkpoint: {path}")
    flow.load_state_dict(weights, strict=False)
    print(f"[GEN] 형상 가중치 적용 | {len(weights)}개 | {path}", flush=True)


def load_text_weights(text, path):
    """Validate the whole replacement state before modifying any text flow block."""
    if text is None:
        raise ValueError("txt_ft requires text-conditioned SLat")
    flow = text.models["slat_flow_model"]
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    expected = {
        f"blocks.{i}.cross_attn.{layer}.weight"
        for i in range(len(flow.blocks))
        for layer in ("to_q", "to_kv")
    }
    if not expected or not isinstance(state, dict) or set(state) != expected:
        raise ValueError(f"Expected merged A11 Q/KV weights for every block in {path}")
    params = dict(flow.named_parameters())
    for name, value in state.items():
        if (
            name not in params
            or not torch.is_tensor(value)
            or value.layout != torch.strided
            or not value.is_floating_point()
            or value.shape != params[name].shape
            or not torch.isfinite(value.to(dtype=params[name].dtype)).all()
        ):
            raise ValueError(f"Invalid A11 weight: {name}")
    report = Path(path).with_name("best.json")
    if Path(path).name == "ft_best.pt" and report.is_file():
        best = json.loads(report.read_text(encoding="utf-8"))
        if best.get("step") == 0 or best.get("improved") is False:
            warnings.warn(f"{path} uses step 0. A11 did not improve validation loss.")
    with torch.no_grad():
        for name, value in state.items():
            params[name].copy_(value)


def validate_branches(branches):
    """A reference is an index into the original list, including zero-weight branches."""
    if not isinstance(branches, (tuple, list)) or not all(isinstance(b, dict) for b in branches):
        raise ValueError("Expected a list of steering objects")
    for i, branch in enumerate(branches):
        ref = branch.get("ortho_to")
        if ref is not None and (type(ref) is not int or not 0 <= ref < len(branches) or ref == i):
            raise ValueError(f"Invalid ortho_to={ref} for branch {i}")


@contextmanager
def steer_text(text, spec):
    """Add weighted text-pair velocity differences for one object's SLat sampling."""
    if spec is not None and not isinstance(spec, dict):
        raise ValueError("Expected a steering object")
    branches = spec.get("branches", [spec]) if spec else []
    validate_branches(branches)
    weights = [float(b.get("alpha", "nan")) * float(b.get("scale", 1)) for b in branches]
    if not all(math.isfinite(w) for w in weights):
        raise ValueError("Expected finite steering weights")
    if not any(weights):
        yield
        return

    from trellis.pipelines.samplers import FlowEulerSampler

    directions = []
    for branch, weight in zip(branches, weights):
        plus = text.encode_text([branch["plus"]])
        minus = text.encode_text([branch["minus"]])
        directions.append((plus, minus, weight, branch.get("ortho_to")))

    sampler = text.slat_sampler
    base = sampler._inference_model

    def steered(model, x_t, t, cond, **kwargs):
        velocity = base(model, x_t, t, cond, **kwargs)
        plain = {
            k: v for k, v in kwargs.items() if k not in ("neg_cond", "cfg_strength", "cfg_interval")
        }

        def predict(embedding):
            return FlowEulerSampler._inference_model(sampler, model, x_t, t, embedding, **plain)

        # A zero-weight branch may still be the reference for another direction.
        deltas = [predict(plus) - predict(minus) for plus, minus, _, _ in directions]
        for delta, (_, _, weight, ref) in zip(deltas, directions):
            if not weight:
                continue
            if ref is not None:
                d = delta.feats.float()
                b = deltas[ref].feats.float()
                d = d - (d * b).sum() / (b * b).sum().clamp_min(1e-12) * b
                delta = delta.replace(d.to(delta.feats.dtype))
            velocity = velocity + delta * weight
        return velocity

    sampler._inference_model = steered
    try:
        yield
    finally:
        sampler._inference_model = base


def sample_mesh(pipe, text, tokens, prompt, spec, seed, app_seed=None, coords=None):
    """Reuse exact sparse coordinates only when SLat has its own RNG seed."""
    cond = {"cond": tokens, "neg_cond": torch.zeros_like(tokens[:1])}
    if coords is None:
        torch.manual_seed(seed)
        sampler = nullcontext()
        if len(tokens) > 1:
            sampler = pipe.inject_sampler_multi_image(
                "sparse_structure_sampler",
                len(tokens),
                pipe.sparse_structure_sampler_params["steps"],
                mode="stochastic",
            )
        with sampler:
            coords = pipe.sample_sparse_structure(cond, 1)
    elif app_seed is None:
        raise ValueError("Reusing coordinates requires app_seed")
    with steer_text(text, spec) if text is not None else nullcontext():
        appearance = (
            text.get_cond([prompt])
            if text is not None
            else {"cond": tokens[:1], "neg_cond": cond["neg_cond"]}
        )
        if app_seed is not None:
            torch.manual_seed(app_seed)
        slat = (text if text is not None else pipe).sample_slat(appearance, coords)
    return pipe.decode_slat(slat, ["mesh", "gaussian"]), coords


def save_snapshots(gaussian, out, args):
    from PIL import Image
    from trellis.utils import render_utils

    angles = [float(np.deg2rad(float(v))) for v in args.snap.split(",")]
    cameras = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(
        angles, [float(np.deg2rad(args.snap_el))] * len(angles), args.snap_r, args.snap_fov
    )
    options = {"resolution": 512, "bg_color": (1, 1, 1)}
    frames = render_utils.render_frames(gaussian, *cameras, options, verbose=False)
    for i, img in enumerate(frames["color"]):
        Image.fromarray(img).save(out / f"{i}.png")


def generate(pipe, args):
    from trellis.utils import postprocessing_utils

    files = sorted(args.pred.glob("*.npy"))
    if args.gen_names:
        wanted = {line.strip() for line in args.gen_names.read_text(encoding="utf-8").splitlines()}
        files = [path for path in files if path.stem in wanted]
    files = files[: args.limit or None]
    if not files:
        raise FileNotFoundError(f"No matching predicted tokens under {args.pred}")
    if args.ss_ft:
        load_structure_weights(pipe, args.ss_ft)

    def read_json(path):
        return json.loads(path.read_text(encoding="utf-8")) if path else {}

    prompts = read_json(args.slat_text)
    text = load_text_pipeline(pipe, args.text_model) if args.slat_text else None
    if getattr(args, "txt_ft", None):
        load_text_weights(text, args.txt_ft)
        print(f"Text SLat | {args.text_model} | merged weights {args.txt_ft}", flush=True)
    app_seed = getattr(args, "app_seed", None)
    cache = getattr(args, "coords_dir", None) if app_seed is not None else None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    runs = read_json(args.steer_runs) if args.steer_runs else {None: read_json(args.slat_steer)}
    if not runs:
        raise ValueError("Empty steering table")
    for tag, table in runs.items():
        if tag is not None and (tag in ("", ".", "..") or tag != Path(tag).name):
            raise ValueError(f"Invalid steering run tag: {tag!r}")
        selected = [path for path in files if tag is None or path.stem in table]
        if not selected:
            raise ValueError(f"No matching tokens for steering run {tag!r}")
        for i, path in enumerate(selected, 1):
            uid = path.stem
            out = args.out / (tag or "") / uid
            target = out / f"{uid}.glb"
            if target.exists():
                continue
            if text is not None and uid not in prompts:
                raise ValueError(f"Missing text prompt for {uid}")
            if args.slat_steer and (getattr(args, "txt_ft", None) or cache) and uid not in table:
                raise ValueError(f"Missing steering parameters for {uid}")
            cached = cache / f"{uid}.npy" if cache is not None else None
            coords = None
            tokens = get_tokens(path)
            if cached is not None and cached.is_file():
                rows = np.load(cached, allow_pickle=False)
                if (
                    rows.ndim != 2
                    or not len(rows)
                    or rows.shape[1] != 4
                    or rows.dtype.kind not in "iu"
                    or np.any(rows[:, 0] != 0)
                    or rows.min() < 0
                    or rows.max() >= 64
                ):
                    raise ValueError(f"Invalid sparse coordinates in {cached}")
                coords = torch.from_numpy(rows).to(tokens.device)
            # TRELLIS needs gradients again for texture baking during GLB export.
            with torch.no_grad():
                result, coords = sample_mesh(
                    pipe,
                    text,
                    tokens,
                    prompts.get(uid),
                    table.get(uid),
                    args.seed,
                    app_seed,
                    coords,
                )
            if cached is not None and not cached.exists():
                temporary = cached.with_suffix(f".{os.getpid()}.tmp.npy")
                np.save(temporary, coords.cpu().numpy())
                temporary.replace(cached)
            gaussian = result["gaussian"][0]
            glb = postprocessing_utils.to_glb(
                gaussian,
                result["mesh"][0],
                simplify=args.simplify,
                texture_size=args.texture_size,
                verbose=False,
            )
            out.mkdir(parents=True, exist_ok=True)
            if args.snap:
                save_snapshots(gaussian, out, args)
            if args.save_occ:
                occ = np.zeros((64, 64, 64), dtype=bool)
                occ[tuple(coords[:, 1:].cpu().numpy().T)] = True
                np.save(out / "occ.npy", np.packbits(occ.reshape(-1)))
            # An interrupted export must never be mistaken for a finished object.
            temporary = out / f".{uid}.{os.getpid()}.tmp.glb"
            try:
                glb.export(str(temporary))
                if temporary.stat().st_size == 0:
                    raise ValueError(f"Empty TRELLIS mesh for {uid}")
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
            print(f"[gen {i}/{len(selected)}] {target}", flush=True)
    print("GEN_DONE")


def run_trellis(args):
    pipe = load_pipeline(args)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "gen":
        generate(pipe, args)
    else:
        with torch.no_grad():
            if args.command == "dino":
                extract_targets(pipe, args)
            else:
                select_yaw(pipe, args)


# endregion


# region A12 post-generation brightness correction


def next_gain(previous, target, measured, p99, k_max=3.0):
    """Return cumulative gain for the ORIGINAL mesh, uncapped gain and ceiling."""
    if not all(math.isfinite(x) for x in (previous, target, measured, p99, k_max)):
        raise ValueError("Non-finite brightness data")
    if min(previous, target, k_max) <= 0 or min(measured, p99) < 0:
        raise ValueError("Invalid brightness data")
    raw = previous * target / max(measured, 1e-3)
    cap = min(k_max, 1.0 / max(p99, 1e-6))
    if not math.isfinite(raw) or raw <= 0:
        raise ValueError("Invalid brightness gain")
    return min(raw, cap), raw, cap


def _read_glb(path):
    """Read TRELLIS GLB 2.0 with one JSON chunk and one embedded binary buffer."""
    raw = Path(path).read_bytes()
    if len(raw) < 28 or struct.unpack_from("<4sII", raw) != (b"glTF", 2, len(raw)):
        raise ValueError(f"Invalid GLB header in {path}")
    size, kind = struct.unpack_from("<I4s", raw, 12)
    if kind != b"JSON" or size % 4 or 28 + size > len(raw):
        raise ValueError(f"Invalid GLB JSON chunk in {path}")
    doc = json.loads(raw[20 : 20 + size])
    length, kind = struct.unpack_from("<I4s", raw, 20 + size)
    buffers = doc.get("buffers", [])
    if (
        kind != b"BIN\0"
        or length % 4
        or 28 + size + length != len(raw)
        or len(buffers) != 1
        or "uri" in buffers[0]
        or not 0 <= length - buffers[0].get("byteLength", -1) <= 3
    ):
        raise ValueError(f"Expected one embedded binary buffer in {path}")
    return doc, memoryview(raw)[28 + size :]


def _glb_bytes(doc, binary):
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    header += b" " * (-len(header) % 4)
    binary.extend(b"\0" * (-len(binary) % 4))
    return b"".join(
        (
            struct.pack("<4sII", b"glTF", 2, 28 + len(header) + len(binary)),
            struct.pack("<I4s", len(header), b"JSON"),
            header,
            struct.pack("<I4s", len(binary), b"BIN\0"),
            binary,
        )
    )


def _base_textures(path, doc, binary):
    """Yield each embedded image once and all base color slots that reference it."""
    from PIL import Image

    def lookup(table, index):
        items = doc.get(table, [])
        if type(index) is not int or not 0 <= index < len(items):
            raise ValueError(f"Invalid GLB {table} index {index!r} in {path}")
        return items[index]

    if not doc.get("materials"):
        raise ValueError(f"Missing GLB materials in {path}")
    by_image = {}
    for material in doc.get("materials", []):
        slot = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if slot is None:
            continue
        texture = lookup("textures", slot.get("index"))
        source = texture.get("source")
        lookup("images", source)
        if texture.get("extensions"):
            raise ValueError(f"Unsupported base color texture extension in {path}")
        by_image.setdefault(source, []).append(slot)
    for index, slots in by_image.items():
        image = doc["images"][index]
        view = lookup("bufferViews", image.get("bufferView"))
        start, length = view.get("byteOffset", 0), view.get("byteLength", 0)
        if (
            "uri" in image
            or view.get("buffer", 0) != 0
            or start < 0
            or length <= 0
            or start + length > doc["buffers"][0]["byteLength"]
        ):
            raise ValueError(f"Invalid embedded texture {index} in {path}")
        try:
            with Image.open(io.BytesIO(binary[start : start + length])) as im:
                rgba = np.array(im.convert("RGBA"))
        except OSError as exc:
            raise ValueError(f"Unreadable texture {index} in {path}") from exc
        if not rgba[..., 3].any():
            raise ValueError(f"Fully transparent texture {index} in {path}")
        yield image, slots, rgba


def _base_factors(doc):
    """glTF factors are linear. Never scale a textured material a second time."""
    for material in doc.get("materials", []):
        pbr = material.get("pbrMetallicRoughness", {})
        if pbr.get("baseColorTexture") is None:
            factor = pbr.get("baseColorFactor")
            if (
                not isinstance(factor, list)
                or len(factor) != 4
                or not all(isinstance(x, (float, int)) and 0 <= x <= 1 for x in factor)
            ):
                raise ValueError("Expected embedded base color texture or RGBA baseColorFactor.")
            yield factor


def _linear_rgb_table():
    x = np.arange(256, dtype=np.float64) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def tex_p99(path, percentile=99):
    """Percentile over pooled linear R, G, B channels of nontransparent pixels."""
    if not 0 <= percentile <= 100:
        raise ValueError("Texture percentile must be between 0 and 100")
    doc, binary = _read_glb(path)
    # A histogram avoids expanding large texture atlases into float arrays.
    histogram = np.zeros(256, dtype=np.int64)
    for _, _, rgba in _base_textures(path, doc, binary):
        values = rgba[..., :3][rgba[..., 3] > 0]
        histogram += np.bincount(values.ravel(), minlength=256)
    linear = _linear_rgb_table()
    factors = [channel for factor in _base_factors(doc) for channel in factor[:3]]
    if factors:
        linear = np.concatenate((linear, factors))
        histogram = np.concatenate((histogram, np.ones(len(factors), dtype=np.int64)))
        order = np.argsort(linear)
        linear, histogram = linear[order], histogram[order]
    rank = (histogram.sum() - 1) * float(percentile) / 100
    low, high = np.searchsorted(histogram.cumsum(), [int(rank), math.ceil(rank)], side="right")
    return float(linear[low] + (linear[high] - linear[low]) * (rank - int(rank)))


def scale_glb(source, target, k):
    """Apply a linear-light gain to embedded base colors, preserving the source."""
    from PIL import Image

    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve() or (target.exists() and source.samefile(target)):
        raise ValueError("A12 needs a separate GLB output path")
    if not math.isfinite(k) or k <= 0:
        raise ValueError(f"Invalid GLB gain {k} for {source}")
    doc, original = _read_glb(source)
    linear = np.clip(_linear_rgb_table() * k, 0, 1)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    table = (srgb * 255 + 0.5).astype(np.uint8)
    binary = bytearray(original)
    count = 0
    for factor in _base_factors(doc):
        factor[:3] = [min(channel * k, 1.0) for channel in factor[:3]]
    for count, (image, slots, rgba) in enumerate(_base_textures(source, doc, original), 1):
        if k == 1:
            continue
        rgba[..., :3] = table[rgba[..., :3]]
        stream = io.BytesIO()
        Image.fromarray(rgba).save(stream, format="PNG")
        data = stream.getvalue()
        # Append rather than repack. A normal map or other material property may
        # share the original texture, image, or even the same buffer view.
        binary.extend(b"\0" * (-len(binary) % 4))
        view_idx = len(doc["bufferViews"])
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        binary.extend(data)
        image_idx = len(doc["images"])
        doc["images"].append({**image, "bufferView": view_idx, "mimeType": "image/png"})
        updated = {}
        for slot in slots:
            index = slot["index"]
            if index not in updated:
                updated[index] = len(doc["textures"])
                doc["textures"].append({**doc["textures"][index], "source": image_idx})
            slot["index"] = updated[index]
    doc["buffers"][0]["byteLength"] = len(binary)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(original.obj if k == 1 else _glb_bytes(doc, binary))
    return count


# endregion
