"""Shared run metadata, content hashes and atomic JSON exports."""

import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

VARIANTS = ("cd", "c", "c2", "v143", "v144b")
DECODER_FORMAT = "roi-prism-v14-v1"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_decoder_run(root):
    """Reject older decoder runs before caching DINO or initializing the flow."""
    path = root / "manifest.json"
    if path.is_file() and read_json(path).get("format") != DECODER_FORMAT:
        raise ValueError(
            f"Incompatible decoder manifest at {path}. V14 needs a fresh --out. "
            "Reuse the G33 Bank and DINO features, then train a new decoder."
        )


def run_path(root, sub, mode, step, drop_roi=None, *, limit=0):
    prefix = "" if mode == "individual" else f"{mode}_"
    suffix = f"_drop_{drop_roi}" if drop_roi else ""
    if limit:
        suffix += f"_n{limit}"
    return root / sub / f"{prefix}step_{step}{suffix}"


def write_report(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def fingerprint(files):
    """Hash selected inputs in order without holding a dataset in memory."""
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.stat().st_size.to_bytes(8, "little"))
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def record_run(root, settings):
    """Allow interrupted runs to resume only when their inputs still match."""
    path = root / "manifest.json"
    if path.is_file():
        if read_json(path) != json.loads(json.dumps(settings, default=str)):
            raise ValueError(
                f"Changed inputs for {root}. Choose a different --out to keep prior results."
            )
    elif root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Missing manifest in populated {root}. Choose a new --out.")
    else:
        write_report(path, settings)


def log_line(message, *, stream=None):
    """Line-based output works in terminals, PyCharm and redirected jobs."""
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    if stream is not None:
        print(line, file=stream, flush=True)


def save_torch(payload, destination):
    """Publish a checkpoint atomically without importing any training stage."""
    import torch

    with TemporaryDirectory(dir=destination.parent, prefix=".ckpt-") as folder:
        temp = Path(folder) / destination.name
        torch.save(payload, temp)
        temp.replace(destination)
