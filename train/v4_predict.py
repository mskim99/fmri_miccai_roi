"""Export C, C-2 or C+D predictions from unseen fMRI queries only."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocess import SYN, read_keys
from train.g33_feat import TOKEN_SHAPE, _save_token
from train.roi_masks import N_ROIS, ROI_NAMES
from train.run_io import VARIANTS, fingerprint, log_line, read_json, record_run, write_report


def load_decoder(weights, variant, step):
    """Load the same variant-specific decoder bundle for prediction and generation."""
    import torch

    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    if (
        variant not in VARIANTS
        or not isinstance(ckpt, dict)
        or ckpt.get("format") != "roi-prism-cd-v1"
        or ckpt.get("variant") != variant
        or ckpt.get("step") != step
        or not {"flow", "lora"} <= ckpt.keys()
    ):
        raise ValueError(f"Incompatible V4 decoder for {variant} step {step} at {weights}")
    flow, lora = ckpt["flow"], ckpt["lora"]
    if variant != "cd":
        if flow is not None or lora is not None:
            raise ValueError(f"Unexpected flow or LoRA in {variant} decoder at {weights}")
    elif (
        not isinstance(flow, dict)
        or not {"model", "rank", "alpha"} <= flow.keys()
        or not isinstance(lora, dict)
        or not lora
    ):
        raise ValueError(f"Missing C+D flow metadata or LoRA adapters in {weights}")
    network = ckpt.get("network")
    if variant == "c2":
        if (
            not isinstance(network, dict)
            or set(network) != {"width", "adapter_dim", "n_subjects", "clip_dim"}
            or network["clip_dim"] is not None
            or {"text", "classes"} & ckpt.keys()
            or not {"bank", "subjects", "model"} <= ckpt.keys()
        ):
            raise ValueError(f"Invalid C-2 decoder metadata at {weights}")
    elif "network" in ckpt and (not isinstance(network, dict) or network.get("clip_dim") is None):
        raise ValueError(f"Missing CLIP dimension for {variant} decoder at {weights}")
    return ckpt


def verify_predictions(folder, weights, uids):
    """Verify the complete ordered export and decoder before loading TRELLIS."""
    uids = list(uids)
    meta = read_json(folder / "manifest.json")
    ready = read_json(folder / "ready.json")
    subject = folder.parents[1]
    variant = meta.get("v4_mode")
    if (
        variant not in VARIANTS
        or meta["subject"] != subject.name
        or meta["run"] != folder.parent.name
        or meta["uids"] != uids
        or weights != subject.parent / variant / f"decoder_{meta['step']}.pt"
        or meta["decoder"] != fingerprint([weights])
        or ready["manifest"] != fingerprint([folder / "manifest.json"])
        or ready["analysis"] != fingerprint([folder / "analysis.npz"])
        or list(ready["tokens"]) != uids
        or {p.stem for p in (folder / "tokens").glob("*.npy")} != set(uids)
        or any(ready["tokens"][u] != fingerprint([folder / "tokens" / f"{u}.npy"]) for u in uids)
    ):
        raise ValueError(f"Inconsistent V4 export at {folder}. Run prediction again.")


def _export(args, folder, subject, sid, uids, queries, model, text, drop_roi):
    import torch

    from train.v4_decoder import GLOBAL, PATCHES

    tokens = folder / "tokens"
    tokens.mkdir(exist_ok=True)
    stale = {path.stem for path in tokens.glob("*.npy")} - set(uids)
    if stale:
        raise ValueError(f"Unexpected prediction UID in {tokens}: {min(stale)}")
    ready = folder / "ready.json"
    analysis = folder / "analysis.npz"
    manifest = fingerprint([folder / "manifest.json"])
    previous = read_json(ready) if ready.is_file() and args.resume else {}
    done = {}
    metadata = {"uids": uids, "roi_names": ROI_NAMES}
    fields = {
        "global_attn": (GLOBAL + 1, N_ROIS),
        "patch_attn": (PATCHES, N_ROIS),
    }
    if text is not None:
        metadata["classes"] = SYN
        fields.update(sem_attn=(N_ROIS,), app_attn=(N_ROIS,), logits=(len(SYN),))
    stats = {k: np.empty((len(uids), *shape), np.float32) for k, shape in fields.items()}
    if (
        previous.get("manifest") == manifest
        and list(previous.get("tokens", {})) == uids
        and analysis.is_file()
        and previous.get("analysis") == fingerprint([analysis])
    ):
        with np.load(analysis, allow_pickle=False) as saved:
            if set(saved.files) != metadata.keys() | fields.keys() or any(
                not np.array_equal(saved[k], v) for k, v in metadata.items()
            ):
                raise ValueError(f"Inconsistent prediction metadata at {analysis}")
            for name, dest in stats.items():
                values = saved[name]
                if (
                    values.shape != dest.shape
                    or values.dtype != dest.dtype
                    or not np.isfinite(values).all()
                ):
                    raise ValueError(f"Invalid {name} at {analysis}")
                dest[:] = values
        for uid in uids:
            path = tokens / f"{uid}.npy"
            checksum = previous["tokens"].get(uid)
            if checksum and path.is_file() and fingerprint([path]) == checksum:
                done[uid] = checksum

    todo = [i for i, uid in enumerate(uids) if uid not in done]
    if not todo:
        log_line(f"[V4 PRED] {subject} | 재사용 {len(uids)}개 | {folder}")
        return
    ready.unlink(missing_ok=True)
    for start in range(0, len(todo), args.g33_bs):
        indices = todo[start : start + args.g33_bs]
        batch = torch.from_numpy(queries[indices]).to(args.device)
        subjects = torch.full((len(indices),), sid, dtype=torch.long, device=args.device)
        out = model(batch, subjects, drop_roi=drop_roi)
        pred = out["tokens"].half().cpu().numpy()
        if pred.shape != (len(indices), *TOKEN_SHAPE) or not np.isfinite(pred).all():
            raise ValueError(f"Invalid V4 tokens for {subject}")
        if text is not None:
            # Both semantic predictions and checkpoint text prototypes are unit vectors.
            out["logits"] = out["semantic"].float() @ text.T
        for name, shape in fields.items():
            values = out[name].float().cpu().numpy()
            if values.shape != (len(indices), *shape) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name} for {subject}")
            stats[name][indices] = values
        del out
        for i, token in zip(indices, pred):
            uid = uids[i]
            path = tokens / f"{uid}.npy"
            _save_token(path, token)
            done[uid] = fingerprint([path])
        log_line(f"[V4 PRED] {subject} | {len(done)}/{len(uids)}")

    with TemporaryDirectory(dir=folder) as tmp:
        staged = Path(tmp) / analysis.name
        np.savez(staged, **metadata, **stats)
        staged.replace(analysis)
    write_report(
        ready,
        {
            "manifest": manifest,
            "analysis": fingerprint([analysis]),
            "tokens": {uid: done[uid] for uid in uids},
        },
    )
    log_line(
        f"[V4 PRED] {subject} | 예측 {len(todo)}개 | 재사용 {len(uids) - len(todo)}개 | {folder}"
    )


def predict(args):
    import torch

    from train.g33_bank import load_bank, load_queries
    from train.pipeline import run_dir
    from train.v4_decoder import ROITokenDecoder

    state, digest = load_bank(args)
    weights = args.out / args.variant / f"decoder_{args.steps}.pt"
    decoder = fingerprint([weights])
    ckpt = load_decoder(weights, args.variant, args.steps)
    if (
        not {"bank", "subjects", "network", "model"} <= ckpt.keys()
        or ckpt["bank"] != digest
        or not set(args.subs) <= set(ckpt["subjects"]) <= set(state["subjects"])
    ):
        raise ValueError(f"Incompatible V4 decoder, bank or subjects at {weights}")
    text = None
    if args.variant != "c2":
        if ckpt.get("classes") != SYN or not isinstance(ckpt.get("text"), torch.Tensor):
            raise ValueError(f"Invalid CLIP classes or text prototypes at {weights}")
        text = ckpt["text"].float()
        if text.shape != (len(SYN), ckpt["network"]["clip_dim"]) or not torch.allclose(
            text.norm(dim=-1), torch.ones(len(SYN)), atol=1e-4
        ):
            raise ValueError(f"Invalid text prototypes at {weights}")
        text = text.to(args.device)
    uids = [key.split("/")[1] for key in read_keys(args.data_root, "test")]
    if set(uids).intersection(key.split("/")[1] for key in state["refs"]):
        raise ValueError("Test UIDs overlap the G33 reference bank.")
    uids = uids[: args.limit or None]
    drop_roi = ROI_NAMES.index(args.drop_roi) if args.drop_roi is not None else None
    model = ROITokenDecoder(state["bank_h"], state["bank_ok"], **ckpt["network"])
    model.load_state_dict(ckpt["model"], strict=True)
    del ckpt
    model.eval().requires_grad_(False).to(args.device)

    with torch.inference_mode():
        for subject in args.subs:
            # Subject indices are relative to all bank peers, even for subset inference.
            sid = state["subjects"].index(subject)
            queries = load_queries(args.out / subject / "g33", subject, state, digest, "test", uids)
            folder = run_dir(args, subject) / "pred"
            record_run(
                folder,
                {
                    "v4_mode": args.variant,
                    "run": folder.parent.name,
                    "subject": subject,
                    "subject_index": sid,
                    "step": args.steps,
                    "uids": uids,
                    "decoder": decoder,
                    "bank": digest,
                    "drop_roi": args.drop_roi,
                    "queries": hashlib.sha256(queries).hexdigest(),
                },
            )
            _export(args, folder, subject, sid, uids, queries, model, text, drop_roi)
