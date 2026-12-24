"""fMRI-Shape annotations, stimulus frames, training targets and reference meshes.

Only the video extraction command requires OpenCV. DINO extraction uses the
image encoder supplied by the inference worker.
"""

from __future__ import annotations

from contextlib import nullcontext
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

FRAMES = tuple(range(2, 8))


# OpenCLIP target names and index order used by the semantic branch.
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


def is_component(value):
    return bool(value) and value not in (".", "..") and not any(c in value for c in "/\\:")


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


def load_fmri(root, subject, key):
    import torch

    path = root / subject / "npy_data" / f"{key}.npy"
    data = np.load(path, allow_pickle=False)
    if data.ndim != 3 or data.shape[0] <= FRAMES[-1] or data.shape[1:] != (256, 256):
        raise ValueError(f"{path} must have shape [T,256,256] with T >= 8, found {data.shape}")
    return torch.from_numpy(data[list(FRAMES)].astype(np.float32, copy=False))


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


def extract_stimulus(key, data_root, out, views):
    """Read only the requested frames of a rotating stimulus."""
    import cv2

    uid = key.split("/")[1]
    dest = out / "frames" / uid
    dest.mkdir(parents=True, exist_ok=True)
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
            for index in range(max(views) + 1):
                if not cap.grab():
                    raise ValueError(f"Cannot read {key} frame {index}")
                if index not in views:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode {key} frame {index}")
                target = dest / f"{views[index]}.png"
                if not cv2.imwrite(str(target), frame):
                    raise OSError(f"Cannot write {target}")
        finally:
            cap.release()


def prepare_frames(data_root, out, *, workers, eval_views, limit=0):
    """Write view zero or all six evaluation views under out/frames/<uid>."""
    keys = read_keys(data_root, "train") + read_keys(data_root, "test")
    if limit < 0 or workers < 1:
        raise ValueError("Provide a positive worker count and nonnegative limit.")
    if len({k.split("/")[1] for k in keys}) != len(keys):
        raise ValueError("Each object must have a unique UID across both splits.")
    keys = keys[: limit or None]
    views = {32 * i: i for i in range(6 if eval_views else 1)}
    work = partial(extract_stimulus, data_root=data_root, out=out, views=views)
    with Pool(workers) if workers > 1 else nullcontext() as pool:
        sequence = pool.imap_unordered(work, keys) if pool is not None else map(work, keys)
        for i, _ in enumerate(sequence, 1):
            if i % 100 == 0 or i == len(keys):
                print(f"[FRAMES] {i}/{len(keys)}", flush=True)
    print(f"[FRAMES] Saved {len(keys) * len(views)} frames to {out / 'frames'}", flush=True)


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


def target_brightness(data_root, frames, view=0, threshold=235, *, hold=0):
    """Mean RGB level over training objects, excluding test and held-out UIDs."""
    from train.g33_feat import split_keys

    uids = [key.split("/")[1] for key in read_keys(data_root, "train")]
    if (data_root / "annotations/core_test_list.txt").exists():
        _exclude_test(data_root, uids)
    train, _ = split_keys(read_keys(data_root, "train"), hold)
    values = [stimulus_foreground(frames / uid / f"{view}.png", threshold).mean() for uid in train]
    return float(np.mean(values))


def extract_targets(pipe, args):
    """Cache finite, per-object DINO tokens in the format used by the decoder."""
    from PIL import Image

    from train.g33_feat import TOKEN_SHAPE, _save_token, _valid_token

    if args.limit < 0 or not 0 <= args.view <= 5 or not 0 < args.thr <= 255:
        raise ValueError("Use --limit >= 0, --view 0 to 5 and --thr 1 to 255.")
    if getattr(args, "uid_list", None):
        frames = [args.frames / u / f"{args.view}.png" for u in read_uids(args.uid_list)]
    else:
        frames = sorted(args.frames.glob(f"*/{args.view}.png"))
    frames = frames[: args.limit or None]
    if not frames:
        raise FileNotFoundError(f"No <uid>/{args.view}.png files under {args.frames}")
    args.out.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(frames, 1):
        target = args.out / f"{path.parent.name}.npy"
        if _valid_token(target):
            continue
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"))
        alpha = ((rgb.min(2) < args.thr) * 255).astype(np.uint8)
        img = pipe.preprocess_image(Image.fromarray(np.dstack([rgb, alpha])))
        tokens = pipe.get_cond([img])["cond"][0]
        array = tokens.detach().half().cpu().numpy()
        if array.shape != TOKEN_SHAPE or not np.isfinite(array).all():
            raise ValueError(f"Expected finite {TOKEN_SHAPE} DINO tokens for {path}")
        _save_token(target, array)
        if i == 1 or i % 50 == 0 or i == len(frames):
            print(f"[DINO] {i}/{len(frames)} | {target}", flush=True)
    print("DINO_DONE", len(frames), flush=True)
