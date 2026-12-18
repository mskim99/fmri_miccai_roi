"""Predict G33 conditioning by matching fMRI to paired training examples."""

from collections import defaultdict
from math import isfinite

import numpy as np
import torch
from torch.nn import functional as F

from preprocess import load_fmri, read_keys
from train.g33_feat import TOKEN_SHAPE
from train.model import _read_encoder, autocast


@torch.inference_mode()
def _descriptors(args, keys):
    """Mean over the six time points and all normalized ViT output tokens."""
    print(f"[G33] {args.subject} | fMRI ViT 로딩 | {args.encoder}", flush=True)
    model, _ = _read_encoder(args.encoder, args.encoder_config)
    model.to(args.device).eval().requires_grad_(False)
    rows = []
    for batch, start in enumerate(range(0, len(keys), args.bs), 1):
        chunk = keys[start : start + args.bs]
        x = torch.stack([load_fmri(args.data_root, args.subject, key) for key in chunk])
        if not torch.isfinite(x).all():
            raise ValueError(f"Non-finite G33 fMRI in {chunk}")
        x = x.to(args.device)
        # Normalize each frame using the foreground only and restore background zeros.
        mask = x != 0
        count = mask.sum((-2, -1), keepdim=True).clamp_min(1)
        centered = (x - x.sum((-2, -1), keepdim=True) / count) * mask
        std = (centered.square().sum((-2, -1), keepdim=True) / count).sqrt()
        frames = (centered / (std + 1e-6)).flatten(0, 1).unsqueeze(1)
        with autocast(args.device):
            features = model(frames)
        row = features.float().mean(1).view(len(x), x.shape[1], -1).mean(1).cpu()
        if not torch.isfinite(row).all():
            raise ValueError(f"Non-finite G33 ViT output in {chunk}")
        rows.append(row)
        done = start + len(chunk)
        if batch == 1 or batch % args.log_every == 0 or done == len(keys):
            print(f"[G33] {args.subject} | fMRI 특징 {done}/{len(keys)}", flush=True)
    return torch.cat(rows)


def _read_dino(path):
    with path.open("rb") as stream:
        data = np.load(stream, allow_pickle=False)
        if not isinstance(data, np.ndarray):
            data.close()
            raise ValueError(f"Expected a DINO array at {path}")
    if data.shape != TOKEN_SHAPE or data.dtype.kind != "f":
        raise ValueError(f"Expected floating DINO tokens {TOKEN_SHAPE} at {path}")
    data = data.astype(np.float32, copy=False)
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite DINO tokens at {path}")
    return torch.from_numpy(data)


def _mix(args, scores, uids):
    # Stable ordering also handles tied or coincident fMRI descriptors.
    indices = scores.argsort(dim=1, descending=True, stable=True)[:, : args.neighbors]
    top = scores.gather(1, indices).double()
    weights = ((top - top.amax(1, keepdim=True)) / args.temperature).softmax(1)
    # Read each selected target at most once per batch. Never stack [B,K,1374,1024].
    requests = defaultdict(list)
    for row, (ids, values) in enumerate(zip(indices.tolist(), weights.tolist())):
        for idx, weight in zip(ids, values):
            if weight > 0:
                requests[uids[idx]].append((row, weight))
    tokens = torch.zeros(len(scores), *TOKEN_SHAPE, dtype=torch.float32)
    for uid, entries in requests.items():
        target = _read_dino(args.dino / f"{uid}.npy")
        for row, weight in entries:
            tokens[row].add_(target, alpha=weight)
    return F.layer_norm(tokens, TOKEN_SHAPE[-1:]).numpy()


def retrieve(args, refs, queries):
    """Yield ordered batches of float32 predictions using train-only DINO references."""
    if min(args.bs, args.neighbors, args.log_every) < 1 or not (
        isfinite(args.temperature) and args.temperature > 0
    ):
        raise ValueError(
            "G33 requires positive batch size, neighbors, temperature and log interval"
        )
    train = set(read_keys(args.data_root, "train"))
    test = set(read_keys(args.data_root, "test"))
    if {k.split("/")[1] for k in train} & {k.split("/")[1] for k in test}:
        raise ValueError("G33 train/test UID overlap")
    if len(set(refs)) != len(refs) or len(refs) < 2 or not set(refs) <= train:
        raise ValueError("Expected at least two distinct core_train references for G33")
    if not set(queries) <= train | test:
        raise ValueError("Unknown G33 query outside core_train and core_test")
    if not queries:
        return

    uids = [key.split("/")[1] for key in refs]
    for uid in uids:
        path = args.dino / f"{uid}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing training DINO tokens: {path}")
    print(
        f"[G33] {args.subject} | 학습 참조 {len(refs)}개 | 예측 {len(queries)}개 "
        f"| 최대 이웃 {args.neighbors}개 | 온도 {args.temperature:g}",
        flush=True,
    )
    # Encode each scan once. Only the reference rows contribute to the center.
    keys = list(dict.fromkeys([*refs, *queries]))
    index = {key: i for i, key in enumerate(keys)}
    features = _descriptors(args, keys)
    features = F.normalize(features - features[: len(refs)].mean(0), dim=1)
    lookup = {uid: i for i, uid in enumerate(uids)}
    for start in range(0, len(queries), args.bs):
        batch = queries[start : start + args.bs]
        scores = features[[index[key] for key in batch]] @ features[: len(refs)].T
        for i, key in enumerate(batch):
            col = lookup.get(key.split("/")[1])
            if col is not None:
                scores[i, col] = -torch.inf
        yield batch, _mix(args, scores, uids)
