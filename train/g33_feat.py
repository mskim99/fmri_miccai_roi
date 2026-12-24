"""Subject-independent train/validation split and atomic NumPy cache helpers."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

TOKEN_SHAPE = (1374, 1024)


def split_keys(keys, hold):
    """Stratify by synset, using one shared UID split for masks, Bank and decoder."""
    groups = {}
    seen = set()
    for key in keys:
        label, uid = key.split("/")
        if not label or not uid or uid in seen:
            raise ValueError(f"Missing category or repeated UID in {key!r}")
        seen.add(uid)
        groups.setdefault(label, []).append(uid)
    if not seen or not 0 <= hold < 1:
        raise ValueError("G33 needs training keys and a holdout in [0,1)")
    held = set()
    if hold:
        rng = np.random.default_rng(0)
        for label in sorted(groups):
            uids = sorted(groups[label])
            if len(uids) < 2:
                raise ValueError(f"Cannot split singleton class {label} for validation")
            n = min(len(uids) - 1, max(1, round(len(uids) * hold)))
            held.update(rng.permutation(uids)[:n].tolist())
    return sorted(seen - held), sorted(held)


def read_dino(path, *, mmap=False):
    """Use one DINO input contract for the preflight and training loop."""
    arr = np.load(path, allow_pickle=False, mmap_mode="r" if mmap else None)
    if isinstance(arr, np.lib.npyio.NpzFile):
        arr.close()
        raise ValueError(f"Expected a single DINO array at {path}")
    if (
        not isinstance(arr, np.ndarray)
        or arr.dtype != np.float16
        or arr.shape != TOKEN_SHAPE
        or not np.isfinite(arr).all()
    ):
        raise ValueError(f"Expected a finite float16 DINO target {TOKEN_SHAPE} at {path}")
    return arr


def _valid_token(path):
    try:
        read_dino(path, mmap=True)
        return True
    except (OSError, ValueError, EOFError, BadZipFile):
        return False


def _save_token(path, token):
    file = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    tmp = Path(file.name)
    try:
        with file:
            np.save(file, token, allow_pickle=False)
        # Read back the staged payload before publishing it to cache consumers.
        saved = np.load(tmp, allow_pickle=False)
        if saved.dtype != token.dtype or not np.array_equal(saved, token):
            raise OSError(f"NumPy cache write verification failed for {path}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
