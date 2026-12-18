"""V4 encz. Convert packed training occupancies into TRELLIS posterior means."""

from os.path import expanduser
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

import preprocess


LATENT_SHAPE = (8, 16, 16, 16)
PACKED_BYTES = 64**3 // 8


def _read_array(path):
    try:
        with path.open("rb") as stream:
            data = np.load(stream, allow_pickle=False)
            if not isinstance(data, np.ndarray):
                data.close()
                raise ValueError("Expected a single NumPy array.")
            return data
    except (EOFError, BadZipFile, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid NumPy array at {path}: {exc}") from exc


def valid_v4_target(path):
    """Only finite float32 posterior means are reusable."""
    try:
        data = _read_array(Path(path))
    except (FileNotFoundError, ValueError):
        return False
    return data.shape == LATENT_SHAPE and data.dtype == np.float32 and bool(np.isfinite(data).all())


def load_voxel(path):
    """Unpack a non-empty 64³ grid in ShapeNet coordinates."""
    packed = _read_array(Path(path))
    if packed.dtype != np.uint8 or packed.size != PACKED_BYTES:
        raise ValueError(
            f"Expected a packed 64³ occupancy ({PACKED_BYTES} uint8 bytes) at {path}, "
            f"got {packed.shape} {packed.dtype}"
        )
    if not packed.any():
        raise ValueError(f"Empty training occupancy at {path}")
    return np.unpackbits(packed).reshape(64, 64, 64)


def _save_target(path, data):
    stream = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            np.save(stream, data, allow_pickle=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def encode_v4_targets(args, *, excluded=()):
    """Encode core_train_list only. All subjects share the same target directory."""
    if args.bs < 1:
        raise ValueError("V4 encz requires a positive batch size.")
    if args.voxels.resolve() == args.out.resolve():
        raise ValueError("Choose separate V4 voxel and target directories.")
    uids = [key.split("/")[1] for key in preprocess.read_keys(args.data_root, "train")]
    if (args.data_root / "annotations/core_test_list.txt").exists():
        preprocess._exclude_test(args.data_root, uids)
    uids = [uid for uid in uids if uid not in excluded]
    if not uids:
        raise ValueError("No usable V4 training objects remain after ZIP exclusions.")
    total = len(uids)
    print(f"[V4 encz] 학습용 형상 확인 | {total}개 | {args.out}", flush=True)
    pending = [
        uid for uid in uids if not (args.resume and valid_v4_target(args.out / f"{uid}.npy"))
    ]
    reused = total - len(pending)
    print(f"[V4 encz] 재사용 {reused}/{total} | 인코딩 대상 {len(pending)}개", flush=True)
    for uid in pending:
        path = args.voxels / f"{uid}.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing training occupancy: {path}")

    if pending:
        import torch
        from inference import _trellis_class

        if str(args.device).startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("V4 encz requires CUDA for this device. Check trellis.python.")
        prefix = f"{expanduser(args.model).rstrip('/')}/ckpts/ss_enc_conv3d_16l8_fp16"
        print(f"[V4 encz] TRELLIS 형상 인코더 로딩 | {prefix} | {args.device}", flush=True)
        _trellis_class(args)
        from trellis import models

        encoder = models.from_pretrained(prefix).to(args.device).eval()
        args.out.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(pending), args.bs):
            batch = pending[start : start + args.bs]
            grids = np.stack([load_voxel(args.voxels / f"{uid}.npy") for uid in batch])
            grid = torch.from_numpy(grids).to(device=args.device, dtype=torch.float32)
            # ShapeNet (x, y, z) maps to TRELLIS (x, 63-z, y).
            grid = grid.permute(0, 1, 3, 2).flip(2)
            with torch.no_grad():
                means = encoder(grid[:, None], sample_posterior=False).float().cpu().numpy()
            if means.shape != (len(batch), *LATENT_SHAPE) or not np.isfinite(means).all():
                raise ValueError(f"Invalid V4 posterior means {means.shape} for {batch}")
            for uid, mean in zip(batch, means):
                _save_target(args.out / f"{uid}.npy", mean)
            done = reused + start + len(batch)
            print(f"[V4 encz] {done}/{total} ({100 * done / total:.1f}%)", flush=True)
    print(f"ENCZ_DONE | {total}/{total} | {args.out}", flush=True)
