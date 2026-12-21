"""Fit one fixed soft ROI mask per subject on fMRI-Shape training frames.

Supply aligned atlas priors from project_atlas.py or matching subject maps.
This standalone command fits all available training scans. For a validation
holdout, supply the priors directly to G33 with --atlas-dir so only training
references contribute to the fit. A precomputed mask is accepted only if
its fitted UIDs exactly match the selected bank references.
"""

from __future__ import annotations

# Also support running this file directly from a checkout.
if __name__ == "__main__" and not __package__:
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import argparse
from pathlib import Path

import numpy as np

from preprocess import FRAMES, is_component, load_fmri, read_keys

ROI_NAMES = ("V1", "V2", "V3", "V4", "LO1", "LO2")
N_ROIS = len(ROI_NAMES)
PATCH, SIDE = 16, 256
GRID = SIDE // PATCH
P = GRID * GRID


def patch_mean(images):
    """Average raw BOLD pixels in the same row-major order as PatchEmbed2D."""
    x = np.asarray(images)
    if x.ndim != 3 or x.shape[1:] != (SIDE, SIDE) or not np.isfinite(x).all():
        raise ValueError("Expected finite [N,256,256] maps in fMRI-Shape coordinates")
    return (
        x.reshape(-1, GRID, PATCH, GRID, PATCH)
        .mean(axis=(2, 4), dtype=np.float64)
        .reshape(len(x), P)
    )


def _prior(values, count, name):
    x = np.asarray(values)
    if x.dtype.kind not in "biuf" or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError(f"{name} must contain finite membership weights in [0,1]")
    if x.shape == (count, SIDE, SIDE):
        return patch_mean(x)
    if x.shape in ((count, GRID, GRID), (count, P)):
        return x.reshape(count, P).astype(np.float64)
    raise ValueError(
        f"{name}: expected {count} aligned maps (256 patches, 16x16 or 256x256), got {x.shape}"
    )


def _check_identity(z, subject):
    if "subject" in z and str(z["subject"].item()) != subject:
        raise ValueError(f"Subject metadata does not match {subject}")
    if "roi_names" in z and list(z["roi_names"].astype(str)) != list(ROI_NAMES):
        raise ValueError(f"{subject}: expected ROI order {ROI_NAMES}")


def read_atlas(path, subject):
    """Optional subject and roi_names metadata are checked when present."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Supply an atlas aligned to this subject's 2D maps."
        )
    with np.load(path, allow_pickle=False) as z:
        _check_identity(z, subject)
        if "atlas" not in z:
            raise ValueError(f"{path} needs an 'atlas' array in ROI order {ROI_NAMES}")
        atlas = _prior(z["atlas"], N_ROIS, "atlas")
        bg = z["background"] if "background" in z else np.ones(P)
        if bg.ndim == 0:
            bg = np.full(P, bg.item())
        if bg.shape in ((P,), (GRID, GRID), (SIDE, SIDE)):
            bg = bg[None]
        bg = _prior(bg, 1, "background")[0]
    return atlas, bg


def fit_mask(bold, atlas, background=None, *, tau=1.0, background_logit=0.0):
    """Compute C[r,p] and M[r,p] from per-frame means X[t,p] and priors A[r,p]."""
    x = np.asarray(bold, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != P or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Need at least two finite [T,256] patch BOLD observations")
    if not np.isfinite(tau) or tau <= 0 or not np.isfinite(background_logit):
        raise ValueError("Use a positive finite tau and finite background logit")
    a = _prior(atlas, N_ROIS, "atlas")
    bg = (
        np.ones(P)
        if background is None
        else _prior(np.asarray(background)[None], 1, "background")[0]
    )
    mass = a.sum(1)
    if np.any(mass == 0):
        missing = [r for r, n in zip(ROI_NAMES, mass) if n == 0]
        raise ValueError(f"Atlas has no support for {missing}. Check atlas projection.")

    time_courses = x @ (a / mass[:, None]).T

    def unit_columns(series):
        centered = series - series.mean(0)
        norms = np.linalg.norm(centered, axis=0)
        variable = norms > 1e-12 * np.maximum(1, np.linalg.norm(series, axis=0))
        normalized = np.divide(centered, norms, out=np.zeros_like(centered), where=variable)
        return normalized, variable

    x_unit, _ = unit_columns(x)  # Constant/padded patches have neutral correlation.
    b_unit, valid = unit_columns(time_courses)
    if not valid.all():
        missing = [r for r, ok in zip(ROI_NAMES, valid) if not ok]
        raise ValueError(f"Constant ROI time courses for {missing}. Check input data and atlas.")
    corr = np.clip(b_unit.T @ x_unit, -1, 1)

    # M = A exp(C / tau) / Z. The background weight defaults to exp(c0 / tau).
    # Keep zero priors exactly zero, including all regions of a background-only patch.
    priors = np.vstack([a, bg])
    if np.any(priors.sum(0) == 0):
        raise ValueError("Each patch needs positive ROI or background support")
    scores = np.vstack([corr, np.full(P, background_logit)])
    with np.errstate(divide="ignore", over="raise"):
        try:
            logits = np.log(priors) + scores / tau
        except FloatingPointError as exc:
            raise ValueError("Unstable tau or background logit") from exc
    weights = np.exp(logits - logits.max(axis=0))
    mask = (weights[:-1] / weights.sum(axis=0)).astype(np.float32)
    if np.any(mask.sum(1) <= 0) or not np.isfinite(mask).all():
        raise ValueError("Degenerate ROI mask. Check priors, tau and background logit.")
    return mask, corr.astype(np.float32)


def build_subject(data, atlas_dir, out, subject, *, tau=1.0, background_logit=0.0):
    """Use only available training examples, preserving the full ordered bank index."""
    if not is_component(subject):
        raise ValueError("Expected a single subject directory name")
    root = Path(data).expanduser()
    source = Path(atlas_dir).expanduser() / f"{subject}.npz"
    dest = Path(out).expanduser() / f"{subject}.npz"
    if source.resolve() == dest.resolve():
        raise ValueError("Use a separate output directory to preserve atlas priors")
    atlas, bg = read_atlas(source, subject)
    keys = read_keys(root, "train")
    if (root / "annotations" / "core_test_list.txt").is_file():
        test_uids = {key.split("/")[1] for key in read_keys(root, "test")}
        if any(key.split("/")[1] in test_uids for key in keys):
            raise ValueError("Training and test UID lists overlap")
    used = [k for k in keys if (root / subject / "npy_data" / f"{k}.npy").is_file()]
    if not used:
        raise FileNotFoundError(f"No training fMRI samples for {subject} under {root}")
    # Discard the full 256x256 data immediately after each example's patch reduction.
    x = np.concatenate([patch_mean(load_fmri(root, subject, k).numpy()) for k in used])
    mask, affinity = fit_mask(x, atlas, bg, tau=tau, background_logit=background_logit)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dest,
        mask=mask,
        affinity=affinity,
        atlas=atlas.astype(np.float32),
        background=bg.astype(np.float32),
        subject=subject,
        roi_names=ROI_NAMES,
        train_keys=keys,
        used_keys=used,
        frames=FRAMES,
        patch_size=PATCH,
        tau=tau,
        background_logit=background_logit,
    )
    print(f"[ROI] {subject} | {len(used)}/{len(keys)} training objects, {len(x)} frames | {dest}")
    return dest


def load_masks(folder, subjects, train_keys, *, available_keys=None):
    """Load fitted masks in model subject order. Reject stale reference lists."""
    masks = []
    for subject in subjects:
        if not is_component(subject):
            raise ValueError("Expected a single subject directory name")
        path = Path(folder).expanduser() / f"{subject}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run python -m train.roi_masks first.")
        with np.load(path, allow_pickle=False) as z:
            required = {"subject", "roi_names", "train_keys", "mask"}
            if not required.issubset(z.files):
                raise ValueError(
                    f"{path} is not a fitted mask. Run python -m train.roi_masks first."
                )
            _check_identity(z, subject)
            if list(z["train_keys"].astype(str)) != list(train_keys):
                raise ValueError(f"{path}: training IDs or order changed. Refit ROI masks.")
            if available_keys is not None and (
                "used_keys" not in z or list(z["used_keys"].astype(str)) != available_keys[subject]
            ):
                raise ValueError(f"{path}: available training scans changed. Refit ROI masks.")
            if "frames" in z and tuple(z["frames"]) != FRAMES:
                raise ValueError(f"{path}: frame indices changed. Refit ROI masks.")
            m = _prior(z["mask"], N_ROIS, "mask").astype(np.float32)
            if np.any(m.sum(1) <= 0) or np.any(m.sum(0) > 1.00001):
                raise ValueError(f"{path}: invalid mask normalization or missing ROI")
            masks.append(m)
    return np.stack(masks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="fMRI-Shape root containing annotations and subject scan folders",
    )
    parser.add_argument(
        "--atlas-dir",
        type=Path,
        required=True,
        help="Aligned <subject>.npz priors in V1, V2, V3, V4, LO1, LO2 order",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="Separate mask directory for G33 --roi-masks"
    )
    parser.add_argument(
        "--subjects", nargs="+", required=True, help="Space-separated subject names"
    )
    parser.add_argument("--tau", type=float, default=1.0, help="Affinity temperature")
    parser.add_argument("--background-logit", type=float, default=0.0, help="Background score c0")
    args = parser.parse_args(argv)
    if len(set(args.subjects)) != len(args.subjects) or any(
        not is_component(sub) or "," in sub for sub in args.subjects
    ):
        parser.error("Use distinct space-separated names such as sub-0001 sub-0006")
    for subject in args.subjects:
        build_subject(
            args.data,
            args.atlas_dir,
            args.out,
            subject,
            tau=args.tau,
            background_logit=args.background_logit,
        )


if __name__ == "__main__":
    main()
