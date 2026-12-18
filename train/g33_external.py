"""Independent G33 condition sources. Only load TorchScript files from trusted sources."""

from zipfile import BadZipFile

import numpy as np

from preprocess import is_component, load_fmri
from train.g33_feat import TOKEN_SHAPE


def _batches(args, keys):
    if args.bs < 1 or not is_component(args.subject):
        raise ValueError("G33 needs a valid subject and a positive batch size.")
    for offset in range(0, len(keys), args.bs):
        batch = list(keys[offset : offset + args.bs])
        for key in batch:
            parts = key.split("/")
            if len(parts) != 2 or not all(is_component(part) for part in parts):
                raise ValueError(f"Invalid G33 synset/uid: {key!r}")
        yield batch


def _token(path):
    try:
        with path.open("rb") as f:
            token = np.load(f, allow_pickle=False)
            if not isinstance(token, np.ndarray):
                token.close()
                raise ValueError("Expected a single array.")
    except (ValueError, EOFError, OverflowError, BadZipFile) as exc:
        raise ValueError(f"Invalid G33 token array at {path}: {exc}") from exc
    if token.shape != TOKEN_SHAPE or token.dtype.kind != "f" or not np.isfinite(token).all():
        raise ValueError(f"Expected finite floating-point G33 tokens {TOKEN_SHAPE} at {path}")
    return token


def read_tokens(args, split, keys):
    """Read exactly the requested UIDs, preserving their order. No fMRI or model required."""
    if split not in ("train", "test"):
        raise ValueError(f"Invalid G33 split: {split!r}")
    folder = args.tokens_root / args.subject / split / "tokens"
    for batch in _batches(args, keys):
        yield batch, np.stack([_token(folder / f"{k.split('/')[1]}.npy") for k in batch])


def scripted(args, keys):
    """Run a trusted, frozen single-input TorchScript model on raw fMRI frames 2–7."""
    import torch

    if not args.model_path.is_file():
        raise FileNotFoundError(f"Missing G33 TorchScript model: {args.model_path}")
    try:
        model = torch.jit.load(str(args.model_path), map_location=args.device).eval()
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Cannot load G33 TorchScript model {args.model_path}: {exc}") from exc

    for batch in _batches(args, keys):
        scans = torch.stack([load_fmri(args.data_root, args.subject, key) for key in batch])
        if not torch.isfinite(scans).all():
            raise ValueError(f"Non-finite fMRI for {args.subject} in {batch}")
        with torch.inference_mode():
            result = model(scans.to(args.device))
            tokens = result.get("cond_tokens") if isinstance(result, dict) else result
            expected = (len(batch), *TOKEN_SHAPE)
            if (
                not torch.is_tensor(tokens)
                or tokens.shape != expected
                or not tokens.is_floating_point()
                or not torch.isfinite(tokens).all()
            ):
                raise ValueError(f"Expected finite TorchScript cond_tokens {expected} for {batch}")
            array = tokens.float().cpu().numpy()
        yield batch, array
