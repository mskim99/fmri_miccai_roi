"""Read-only DINO targets, training-only texture PCA, and fixed CLIP category vectors."""

from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np
import torch

from preprocess import SYN
from train.clip_block import load_prototypes, validate_text
from train.g33_feat import TOKEN_SHAPE, read_dino
from train.run_io import log_line, save_torch


def _text(args, *, check):
    local = args.out / "v15_prototypes.pt"
    source = args.prototypes or args.targets / "clip_prototypes.pt"
    if args.resume:
        source = local
    if source.is_file():
        if source.suffix == ".npy":
            # An unlabelled array must already follow preprocess.SYN.
            text = torch.from_numpy(np.load(source, allow_pickle=False))
            classes = SYN
        else:
            obj = torch.load(str(source), map_location="cpu", weights_only=True)
            if not isinstance(obj, dict):
                raise ValueError(f"{source}: expected CLIP 'classes' and 'text'")
            for key, wanted in (
                ("clip_model", args.clip_model),
                ("clip_pretrained", str(args.clip_pretrained)),
            ):
                if key in obj and obj[key] != wanted:
                    raise ValueError(f"{source}: {key} mismatch")
            classes, text = obj.get("classes"), obj.get("text")
    elif args.prototypes or args.resume:
        raise FileNotFoundError(f"Missing CLIP prototypes: {source}")
    else:
        if check:
            import open_clip  # noqa: F401 - check actual import, not just package discovery

            log_line("[V15] OpenCLIP import OK. Weights are loaded only at training time.")
            return None
        log_line(f"[V15] OpenCLIP text | {args.clip_model} | {args.clip_pretrained}")
        text, classes = load_prototypes(args.clip_model, args.clip_pretrained), SYN
    validate_text(text, classes, 1024)
    text = text.detach().to(dtype=torch.float32, device="cpu").contiguous()
    if not check and not args.resume:
        local.parent.mkdir(parents=True, exist_ok=True)
        save_torch(
            dict(
                classes=SYN,
                text=text,
                clip_model=args.clip_model,
                clip_pretrained=str(args.clip_pretrained),
            ),
            local,
        )
    return text


# S3's directional frequency descriptors. V14 may have saved only view 0,
# so prefer the original texture.npz or precomputed app_target.npz.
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


def _frame_features(args, keys):
    import cv2

    valid, rows = [], []
    root = args.targets / "frames"
    log_line(f"[V15] No compatible appearance PCA. Using saved views in {root}.")
    for i, key in enumerate(keys, 1):
        folder = root / key.split("/")[1]
        views = [folder / f"{j}.png" for j in range(6)]
        found = [p for p in views if p.is_file()]
        if not found:
            raise FileNotFoundError(
                f"No appearance targets for {key}. Provide app_target.npz, texture.npz "
                f"or existing images under {folder}. With holdout, PCA must fit refs only."
            )
        descriptors = []
        for path in found:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Invalid stimulus frame {path}")
            row = texture(image)
            if row is not None:
                descriptors.append(row)
        if descriptors:
            valid.append(key)
            rows.append(np.mean(descriptors, axis=0))
        if i % 100 == 0:
            log_line(f"[V15] Appearance PCA | {i}/{len(keys)}")
    if not rows:
        raise ValueError(f"No foreground found in training frames at {root}")
    values = np.asarray(rows, dtype=np.float32)
    return dict(keys=valid, tex_ob=values[:, :12], band_hi=values[:, 12])


def _app_rows(args, refs, held):
    path = args.app_tgt or args.targets / "app_target.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as z:
            if not held or ("fit_keys" in z and sorted(z["fit_keys"].astype(str)) == sorted(refs)):
                return {k: z[k] for k in ("keys", "app", "ok")}
            log_line("[V15] Refit appearance PCA on training refs to exclude held UIDs.")
    elif path != args.targets / "app_target.npz":
        raise FileNotFoundError(f"Missing requested appearance targets: {path}")
    texture_path = args.targets / "texture.npz"
    if texture_path.is_file():
        with np.load(texture_path, allow_pickle=False) as source:
            return appearance_targets(refs, held, source)
    return appearance_targets(refs, held, _frame_features(args, refs + held))


def _appearance(args, refs, held):
    table = _app_rows(args, refs, held)
    keys = np.asarray(table["keys"]).astype(str)
    app, valid = np.asarray(table["app"], np.float32), np.asarray(table["ok"], bool)
    if keys.ndim != 1 or app.shape != (len(keys), 2) or valid.shape != keys.shape:
        raise ValueError("Appearance targets require keys[N], app[N,2], ok[N].")
    rows = {key.split("/")[-1]: j for j, key in enumerate(keys)}
    if len(rows) != len(keys):
        raise ValueError("Duplicate appearance UID")
    values = np.zeros((len(refs) + len(held), 2), np.float32)
    ok = np.zeros(len(values), bool)
    for i, key in enumerate(refs + held):
        uid = key.split("/")[1]
        j = rows.get(uid)
        if j is not None and valid[j]:
            if keys[j] not in (uid, key) or not np.isfinite(app[j]).all():
                raise ValueError(f"Invalid appearance target for {key}")
            values[i], ok[i] = app[j], True
    if not ok[: len(refs)].any():
        raise ValueError("No valid training appearance targets matching reference UIDs")
    log_line(
        f"[V15] Appearance valid train={ok[: len(refs)].sum()}/{len(refs)}, "
        f"held={ok[len(refs) :].sum()}/{len(held)}"
    )
    return torch.from_numpy(values), torch.from_numpy(ok)


def _dino(args, keys, cache):
    paths, digest = [], hashlib.sha256()
    cached = torch.empty((len(keys), *TOKEN_SHAPE), dtype=torch.float16) if cache else None
    for i, key in enumerate(keys):
        synset, uid = key.split("/")
        if synset not in SYN:
            raise ValueError(f"Unknown category {synset}")
        path = args.dino / f"{uid}.npy"
        # read_dino validates dtype, exact shape and finite values. No fallback generation.
        tokens = read_dino(path)
        digest.update(key.encode() + b"\0")
        digest.update(tokens.tobytes())
        if cache:
            cached[i].copy_(torch.from_numpy(tokens))
        paths.append(path)
        if (i + 1) % 200 == 0 or i + 1 == len(keys):
            log_line(f"[V15] DINO read-only | {i + 1}/{len(keys)} | cache={cache}")
    return paths, cached, digest.hexdigest()


def validate_targets(args, refs, held):
    """Preflight all targets without loading model weights or writing caches."""
    _dino(args, refs + held, False)
    _appearance(args, refs, held)
    _text(args, check=True)


class Targets:
    def __init__(self, args, refs, held):
        keys = refs + held
        self.paths, self.cached, dino_hash = _dino(args, keys, args.cache_dino)
        self.labels = torch.tensor([SYN.index(k.split("/")[0]) for k in keys])
        self.app, self.ok = _appearance(args, refs, held)
        self.prototypes = _text(args, check=False)
        self.identity = {
            "dino": dino_hash,
            "appearance": hashlib.sha256(
                self.app.numpy().tobytes() + self.ok.numpy().tobytes()
            ).hexdigest(),
            "clip": hashlib.sha256(self.prototypes.numpy().tobytes()).hexdigest(),
        }

    def batch(self, pairs):
        ids = [int(j) for _, j in pairs]
        if self.cached is not None:
            tokens = self.cached[ids]
        else:
            tokens = torch.stack([torch.from_numpy(read_dino(self.paths[j])) for j in ids])
        return dict(
            cond_tokens=tokens, cls=self.labels[ids], app=self.app[ids], app_ok=self.ok[ids]
        )
