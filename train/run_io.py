"""Shared run metadata, content hashes and atomic JSON exports."""

import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

SEMANTIC_LABELS = {
    "v145a": "V14-5A",
    "v145b": "V14-5B",
    "v145ab": "V14-5A+B",
    "v146b": "V14-6B",
    "v146random": "V14-6 random groups",
    "v146ab": "V14-6A+B",
    "v146abc": "V14-6A+B+C",
    "v147a": "V14-7A",
    "v147ab": "V14-7A+B",
    "v148a": "V14-8A",
    "v148ab": "V14-8A+B",
    "v149a2": "V14-9A-2",
    "v149a3": "V14-9A-3",
    "v1410a": "V14-10A",
    "v1410ab": "V14-10A+B",
    "v1411a": "V14-11A",
    "v1411ab": "V14-11A+B",
}
SEMANTIC_VARIANTS = tuple(SEMANTIC_LABELS)
V145_VARIANTS = ("v145a", "v145b", "v145ab")
GROUP_VARIANTS = ("v146random", "v146ab", "v146abc")
V146_VARIANTS = ("v146b", *GROUP_VARIANTS)
V147_VARIANTS = ("v147a", "v147ab")
V148_VARIANTS = ("v148a", "v148ab")
V149_VARIANTS = ("v149a2", "v149a3")
V1410_VARIANTS = ("v1410a", "v1410ab")
V1411_VARIANTS = ("v1411a", "v1411ab")
PATCH_VARIANTS = (*V1410_VARIANTS, *V1411_VARIANTS)
DIRECT_VARIANTS = (*V149_VARIANTS, *PATCH_VARIANTS)
CLS_VARIANTS = ("v149a3", *PATCH_VARIANTS)
# These runs own their G33 Bank and share only precomputed DINO targets.
ISOLATED_VARIANTS = (*V147_VARIANTS, *V148_VARIANTS, *DIRECT_VARIANTS)
TRACED_VARIANTS = VARIANTS = SEMANTIC_VARIANTS
DECODER_FORMAT = "roi-prism-v14-v1"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_decoder_run(root):
    """Reject older decoder runs before caching DINO."""
    path = root / "manifest.json"
    if path.is_file() and read_json(path).get("format") != DECODER_FORMAT:
        raise ValueError(
            f"Incompatible decoder manifest at {path}. V14 needs a fresh --out. "
            "Build a fresh G33 Bank and verify the DINO features, then train a new decoder."
        )


def run_path(root, sub, mode, step, drop_roi=None, *, limit=0):
    prefix = f"{mode}_"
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
