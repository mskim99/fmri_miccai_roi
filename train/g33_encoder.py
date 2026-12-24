"""Subject-specific G33 soft masks and shared, frozen ROI ViT encodings."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import torch

from preprocess import FRAMES, _exclude_test, is_component, load_fmri, read_keys
from train.model import _read_encoder, autocast
from train.roi_layers import encode_roi_frames
from train.run_io import CLS_VARIANTS, GROUP_VARIANTS, PATCH_VARIANTS
from train.roi_masks import (
    PATCH,
    ROI_NAMES,
    P,
    fit_mask,
    load_masks,
    patch_mean,
    read_atlas,
)


def _prefit(path, subject, train, refs):
    """The training list can include held-out UIDs. The actual fit cannot."""
    with np.load(path, allow_pickle=False) as z:
        if not {"used_keys", "train_keys"} <= set(z.files):
            raise ValueError(f"Missing mask fit metadata in {path}. Refit from an aligned atlas.")
        used = z["used_keys"].astype(str).tolist()
        declared = z["train_keys"].astype(str).tolist()
        if len(used) != len(refs) or set(used) != set(refs):
            raise ValueError(
                f"{path}: used_keys must match G33 training references. "
                "Refit from an atlas when changing the holdout."
            )
        if len(declared) != len(set(declared)) or set(declared) not in (set(train), set(refs)):
            raise ValueError(f"Unexpected training IDs in {path}")
        if "patch_size" in z and z["patch_size"].item() != PATCH:
            raise ValueError(f"Incompatible mask patch size in {path}")
    return load_masks(path.parent, [subject], declared, available_keys={subject: used})[0]


def mask_for_subject(args, subject, refs):
    """Fit exclusively on the reference set or verify a mask fitted to that set."""
    if not is_component(subject):
        raise ValueError("Expected one G33 subject")
    train = read_keys(args.data_root, "train")
    if (args.data_root / "annotations/core_test_list.txt").is_file():
        _exclude_test(args.data_root, [key.split("/")[1] for key in train])
    if not refs or len(set(refs)) != len(refs) or not set(refs) <= set(train):
        raise ValueError("G33 mask requires distinct core_train keys")
    dest = args.bank_dir / "masks" / f"{subject}.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    variant = getattr(args, "variant", None)
    grouped = variant in GROUP_VARIANTS
    if args.atlas_dir or grouped:
        bold = np.empty((len(refs), len(FRAMES), P), dtype=np.float64)
        for i, key in enumerate(refs, 1):
            bold[i - 1] = patch_mean(load_fmri(args.data_root, subject, key).numpy())
            if i == 1 or i % 100 == 0 or i == len(refs):
                print(f"[G33 ROI] {subject} | 마스크 학습 참조 {i}/{len(refs)}", flush=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".g33-mask-") as tmp:
        staged = Path(tmp) / dest.name
        if args.atlas_dir:
            src = args.atlas_dir / dest.name
            if src.resolve() == dest.resolve():
                raise ValueError("Keep G33 mask output separate from the atlas directory.")
            atlas, bg = read_atlas(src, subject)
            mask, corr = fit_mask(bold.reshape(-1, P), atlas, bg, tau=args.tau)
            np.savez_compressed(
                staged,
                subject=subject,
                roi_names=ROI_NAMES,
                mask=mask,
                affinity=corr,
                atlas=atlas.astype(np.float32),
                background=bg.astype(np.float32),
                train_keys=train,
                used_keys=refs,
                frames=FRAMES,
                patch_size=PATCH,
                tau=args.tau,
                background_logit=0.0,
            )
        elif args.roi_masks:
            src = args.roi_masks / dest.name
            mask = _prefit(src, subject, train, refs)
            if src.resolve() != dest.resolve():
                copyfile(src, staged)
        else:
            raise ValueError(
                "G33 ROI needs subject-aligned atlas priors or precomputed soft ROI masks."
            )
        if staged.exists():
            # Reopen and verify identity, fit columns, and exact mask before publishing.
            if not np.array_equal(_prefit(staged, subject, train, refs), mask):
                raise OSError(f"ROI mask write verification failed for {subject}")
            staged.replace(dest)
    print(f"[G33 ROI] {subject} | 고정 마스크 {mask.shape} | {dest}", flush=True)
    if grouped:
        from train.roi_groups import fit_groups

        groups = fit_groups(bold.reshape(-1, P), mask, random=variant == "v146random")
        counts = (groups.sum(-1) > 0).sum(-1).tolist()
        print(f"[G33 DETAIL] {subject} | {variant} | 그룹 수 {counts}", flush=True)
        return torch.from_numpy(mask), groups
    return torch.from_numpy(mask)


def _descriptor(features, subject, batch):
    """Apply identical temporal pooling and normalization to patch and CLS streams."""
    rows = features.float().mean(dim=1)
    rows = rows - rows.mean(dim=-1, keepdim=True)
    norms = rows.norm(dim=-1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms <= 1e-6).any():
        raise ValueError(f"Non-finite or constant G33 ROI descriptor for {subject} in {batch}")
    return (rows / norms).cpu()


@torch.inference_mode()
def encode_batches(args, subject, encoder_path, mask, keys, *, groups=None):
    """Yield [batch, ROI, channel] centered unit descriptors in the requested order."""
    if not is_component(subject) or args.bs < 1 or args.log_every < 1:
        raise ValueError("G33 needs a subject and positive batch size and log interval")
    mask = torch.as_tensor(mask, dtype=torch.float32)
    if (
        mask.shape != (len(ROI_NAMES), P)
        or not torch.isfinite(mask).all()
        or (mask < 0).any()
        or (mask.sum(-1) <= 0).any()
        or (mask.sum(0) > 1.00001).any()
    ):
        raise ValueError(f"Invalid G33 ROI mask for {subject}")
    if not keys:
        return
    print(f"[G33 ROI] {subject} | 동결 ViT 로딩 | {encoder_path}", flush=True)
    enc, _ = _read_encoder(encoder_path, args.encoder_config)
    if enc.patch_embed.num_patches != P or enc.pos_embed.shape[1] != P + 1:
        raise ValueError(f"G33 ROI requires a {P}-patch fMRI ViT")
    enc = enc.eval().requires_grad_(False).to(args.device)
    masks = mask[None].to(args.device)
    variant = getattr(args, "variant", None)
    return_cls = variant in CLS_VARIANTS
    return_patches = variant in PATCH_VARIANTS
    if groups is not None:
        from train.roi_groups import group_metadata

        meta = group_metadata(groups)
        groups = groups[None].to(args.device)
    for i, start in enumerate(range(0, len(keys), args.bs), 1):
        batch = keys[start : start + args.bs]
        scans = torch.stack([load_fmri(args.data_root, subject, key) for key in batch])
        if not torch.isfinite(scans).all():
            raise ValueError(f"Non-finite G33 fMRI for {subject} in {batch}")
        # The same subject's encoder processes all ROIs and all time points.
        index = torch.zeros(len(batch), dtype=torch.long, device=args.device)
        with autocast(args.device):
            features = encode_roi_frames(
                scans.to(args.device),
                index,
                (enc,),
                masks,
                groups=groups,
                return_cls=return_cls,
                return_patches=return_patches,
            )
        if return_patches:
            features, extra, patches = features
        elif return_cls or groups is not None:
            features, extra = features
        rows = _descriptor(features, subject, batch)
        done = start + len(batch)
        if i == 1 or i % args.log_every == 0 or done == len(keys):
            print(
                f"[G33 ROI] {subject} | 인코딩 {done}/{len(keys)} ({done / len(keys):.1%})",
                flush=True,
            )
        if return_patches:
            yield batch, rows, _descriptor(extra, subject, batch), patches.half().cpu()
        elif return_cls:
            yield batch, rows, _descriptor(extra, subject, batch)
        elif groups is not None:
            yield batch, rows, torch.cat((extra.cpu(), meta.expand(len(batch), -1, -1, -1)), -1)
        else:
            yield batch, rows
