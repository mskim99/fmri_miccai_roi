"""Subject-independent train/validation split and atomic NumPy cache helpers."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

TOKEN_SHAPE = (1374, 1024)


def split_for_v4(uids, hold):
    """Use one deterministic UID split for bank construction and decoder training."""
    uids = sorted(uids)
    if not 0 <= hold < 1 or (hold and len(uids) < 2):
        raise ValueError("V4 holdout requires at least two train UIDs and 0 <= hold < 1")
    n = min(len(uids) - 1, max(1, round(len(uids) * hold))) if hold else 0
    held = set(np.random.default_rng(0).permutation(uids)[:n].tolist())
    return [uid for uid in uids if uid not in held], sorted(held)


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
