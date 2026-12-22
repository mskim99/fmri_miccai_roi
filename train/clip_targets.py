"""Offline OpenCLIP targets shared by all subjects, with train-only class centers."""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import torch

import preprocess
from train.g33_feat import split_for_v4
from train.run_io import fingerprint, log_line, save_torch

_FORMAT = "roi-prism-openclip-v1"
_EPS = 1e-6


def _prompts():
    return [f"a 3D object of {preprocess.CLASSES[s]}" for s in preprocess.SYN]


def _teacher(args, cached=None):
    local = Path(args.clip_pretrained).expanduser()
    if local.is_file():
        return str(local.resolve()), fingerprint([local])
    if cached is not None and cached.get("weights_hash") is not None:
        # A resumed V14-3 model embeds its original frozen blocks.
        if (
            getattr(args, "resume", False)
            and (args.out / "v143/state_latest.pt").is_file()
            and cached.get("pretrained") == str(local.resolve())
        ):
            return str(local.resolve()), cached["weights_hash"]
        raise FileNotFoundError(f"Missing pretrained OpenCLIP weights at {local}")
    return str(args.clip_pretrained), None


def verify_teacher(args, meta):
    pretrained, digest = _teacher(args, meta)
    if (meta.get("model"), meta.get("pretrained"), meta.get("weights_hash")) != (
        args.clip_model,
        pretrained,
        digest,
    ):
        raise ValueError("V14-3 OpenCLIP weights and CLIP targets disagree")


def _inputs(args, cached=None):
    if min(args.clip_bs, args.log_every) < 1 or args.view < 0:
        raise ValueError("Expected positive CLIP batch size and log interval and nonnegative view")
    if not args.clip_model or not args.clip_pretrained:
        raise ValueError("Specify an OpenCLIP model and pretrained tag or local weights")
    keys = preprocess.read_keys(args.data_root, "train")
    categories = {uid: syn for syn, uid in (key.split("/") for key in keys)}
    test = {key.split("/")[1] for key in preprocess.read_keys(args.data_root, "test")}
    overlap = test.intersection(categories)
    if overlap:
        raise ValueError(f"CLIP train/test UID overlap: {min(overlap)}")
    unknown = set(categories.values()).difference(preprocess.SYN)
    if unknown:
        raise ValueError(f"Unknown CLIP training category: {min(unknown)}")
    train, val = split_for_v4(categories, args.hold)
    images = [args.frames / uid / f"{args.view}.png" for uid in train + val]
    if cached is not None and not any(p.is_file() for p in images):
        if not cached.get("frames_hash"):
            raise ValueError("Missing image digest in CLIP targets")
        log_line("[CLIP] 원본 프레임 없음 | 캐시 무결성, UID, 클래스, 분할, 모델, 뷰만 검증합니다.")
        frames_hash = cached["frames_hash"]
    else:
        for path in images:
            if not path.is_file():
                raise FileNotFoundError(f"Missing CLIP target image {path}. Run frames first.")
        frames_hash = fingerprint(images)
    pretrained, weights_hash = _teacher(args, cached)
    meta = {
        "format": _FORMAT,
        "model": args.clip_model,
        "pretrained": pretrained,
        "weights_hash": weights_hash,
        "classes": list(preprocess.SYN),
        "prompts": _prompts(),
        "train": train,
        "val": val,
        "synsets": [categories[uid] for uid in train + val],
        "hold": args.hold,
        "view": args.view,
        "splits_hash": fingerprint(
            args.data_root / "annotations" / f"core_{s}_list.txt" for s in ("train", "test")
        ),
        "frames_hash": frames_hash,
    }
    return meta, images


def _unit(features, count, name):
    features = features.detach().to(device="cpu", dtype=torch.float32)
    if features.ndim != 2 or features.size(0) != count or not features.size(1):
        raise ValueError(f"Invalid CLIP {name} shape: {tuple(features.shape)}")
    norms = features.norm(dim=1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms <= _EPS).any():
        raise ValueError(f"Non-finite or zero CLIP {name} embedding")
    return features / norms


@torch.inference_mode()
def _encode(args, meta, images):
    # Keep the teacher and its dependencies outside the training process.
    import open_clip
    from PIL import Image

    log_line(f"[CLIP] {meta['model']} | {meta['pretrained']} | {args.device}")
    model, _, transform = open_clip.create_model_and_transforms(
        meta["model"], pretrained=meta["pretrained"]
    )
    model = model.to(args.device).eval().requires_grad_(False)
    tokens = open_clip.get_tokenizer(meta["model"])(meta["prompts"])
    text = _unit(model.encode_text(tokens.to(args.device)), len(meta["prompts"]), "text")
    batches = []
    for step, start in enumerate(range(0, len(images), args.clip_bs), 1):
        batch = []
        for path in images[start : start + args.clip_bs]:
            with Image.open(path) as image:
                batch.append(transform(image.convert("RGB")))
        features = model.encode_image(torch.stack(batch).to(args.device))
        image_features = _unit(features, len(batch), "image")
        if image_features.size(1) != text.size(1):
            raise ValueError("CLIP image and text embedding widths differ")
        batches.append(image_features)
        done = start + len(batch)
        if step == 1 or step % args.log_every == 0 or done == len(images):
            log_line(f"[CLIP] 학습 및 검증 이미지 {done}/{len(images)}")
    return text, torch.cat(batches)


def _digest(meta, text, images):
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True, allow_nan=False).encode())
    for features in (text, images):
        digest.update(features.contiguous().numpy().tobytes())
    return digest.hexdigest()


def _read(path):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError, IndexError) as exc:
        raise ValueError(f"Unreadable CLIP cache at {path}") from exc
    meta = payload.get("meta") if isinstance(payload, dict) else None
    if not isinstance(meta, dict) or meta.get("format") != _FORMAT:
        raise ValueError(f"Invalid CLIP cache format at {path}")
    if meta.get("classes") != preprocess.SYN or meta.get("prompts") != _prompts():
        raise ValueError(f"CLIP class order or prompts differ at {path}")
    train, val = meta.get("train"), meta.get("val")
    if not isinstance(train, list) or not train or not isinstance(val, list):
        raise ValueError(f"Invalid CLIP split at {path}")
    uids = train + val
    synsets = meta.get("synsets")
    if (
        not all(isinstance(uid, str) for uid in uids)
        or len(set(uids)) != len(uids)
        or not isinstance(synsets, list)
        or len(synsets) != len(uids)
        or any(syn not in preprocess.SYN for syn in synsets)
    ):
        raise ValueError(f"Invalid CLIP UIDs or categories at {path}")
    text, images = payload.get("text"), payload.get("images")
    for features, rows in ((text, len(preprocess.SYN)), (images, len(uids))):
        if (
            not torch.is_tensor(features)
            or features.dtype != torch.float32
            or features.ndim != 2
            or features.size(0) != rows
            or not features.size(1)
            or not torch.allclose(features.norm(dim=1), torch.ones(rows), atol=1e-5)
        ):
            raise ValueError(f"Invalid CLIP vectors at {path}")
    if text.size(1) != images.size(1) or payload.get("digest") != _digest(meta, text, images):
        raise ValueError(f"CLIP cache integrity check failed at {path}")
    return meta, text, images


def prepare_clip(args) -> Path:
    """Cache a single set of targets, even when multiple subjects share the run."""
    path = args.out / "clip" / "targets.pt"
    source = path if path.is_file() else getattr(args, "reuse_clip", None)
    if source:
        cached, text, features = _read(source)
        offline = getattr(args, "variant", None) == "v143"
        meta, _ = _inputs(args, cached if offline else None)
        if cached != meta:
            changed = [k for k in meta if cached.get(k) != meta[k]]
            raise ValueError(f"Changed CLIP inputs {changed} at {source}. Choose a new --out.")
        if path.is_file():
            log_line(f"[CLIP] 검증된 타깃 재사용 | {path}")
            return path
        log_line(f"[CLIP] 기존 타깃 검증 및 복사 | {source} → {path}")
    else:
        meta, images = _inputs(args)
        text, features = _encode(args, meta, images)
    payload = {"meta": meta, "text": text, "images": features}
    payload["digest"] = _digest(meta, text, features)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_torch(payload, path)
    log_line(f"[CLIP] 타깃 저장 | 학습 {len(meta['train'])} · 검증 {len(meta['val'])} | {path}")
    return path


def load_clip(path, train_uids, val_uids):
    """Return CPU targets in requested order. Only training rows contribute to centers."""
    meta, text, images = _read(path)
    train, val = list(train_uids), list(val_uids)
    if sorted(train) != meta["train"] or sorted(val) != meta["val"]:
        raise ValueError(f"CLIP training/validation split differs at {path}. Check --hold.")
    uids = train + val
    positions = {uid: i for i, uid in enumerate(meta["train"] + meta["val"])}
    order = [positions[uid] for uid in uids]
    classes = meta["classes"]
    labels = torch.tensor([classes.index(meta["synsets"][i]) for i in order], dtype=torch.long)
    images = images[order]
    fit = labels[: len(train)]
    counts = torch.bincount(fit, minlength=len(classes))
    centers = torch.zeros_like(text).index_add_(0, fit, images[: len(train)])
    centers /= counts.clamp_min(1).unsqueeze(1)
    appearance = images - centers[labels]
    valid = (counts[labels] > 0) & (appearance.norm(dim=1) > _EPS)
    appearance[~valid] = 0
    return {
        "meta": meta,
        "uids": uids,
        "classes": classes,
        "text": text,
        "labels": labels,
        "appearance": appearance,
        "app_valid": valid,
    }
