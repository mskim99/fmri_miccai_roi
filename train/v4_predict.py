"""Export V14-4B, V14-3, C, C-2 or C+D predictions from unseen fMRI queries only."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocess import SYN, read_keys
from train.g33_feat import TOKEN_SHAPE, _save_token
from train.roi_masks import N_ROIS, ROI_NAMES
from train.run_io import (
    DECODER_FORMAT,
    VARIANTS,
    fingerprint,
    log_line,
    read_json,
    record_run,
    write_report,
)


def load_decoder(weights, variant, step):
    """Load the same variant-specific decoder bundle for prediction and generation."""
    import torch

    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("format") != DECODER_FORMAT:
        raise ValueError(
            f"Expected a V14 decoder at {weights}. Older models require a new V14 run "
            "using the existing G33 Bank and DINO features."
        )
    network = ckpt.get("network")
    if variant == "v144b" and ckpt.get("variant") == variant:
        from train.v144b import validate_network

        validate_network(network)
    if variant == "v143" and ckpt.get("variant") == variant:
        from train.v143 import phase_at, validate_network

        validate_network(network)
        if phase_at(step, network) == "branch":
            raise ValueError(
                "V14-3 branch-only checkpoint. Choose a step after geometry training begins."
            )
    if (
        variant not in VARIANTS
        or ckpt.get("variant") != variant
        or ckpt.get("step") != step
        or not {"flow", "lora", "subjects", "bank", "model"} <= ckpt.keys()
        or not isinstance(ckpt["model"], dict)
        or not ckpt["model"]
        or not isinstance(network, dict)
        or (
            variant not in ("v143", "v144b")
            and set(network) != {"width", "adapter_dim", "n_subjects", "clip_dim"}
        )
        or any(
            type(network[k]) is not int or network[k] < (2 if k == "width" else 1)
            for k in ("width", "adapter_dim", "n_subjects")
        )
        or network["width"] < 2
    ):
        raise ValueError(f"Incompatible V14 decoder for {variant} step {step} at {weights}")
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
    dim = network["clip_dim"]
    if variant == "c2":
        if dim is not None or {"text", "classes"} & ckpt.keys():
            raise ValueError(f"Invalid C-2 decoder metadata at {weights}")
    else:
        text = ckpt.get("text")
        if (
            type(dim) is not int
            or dim < 2
            or ckpt.get("classes") != SYN
            or not isinstance(text, torch.Tensor)
            or text.shape != (len(SYN), dim)
            or not torch.allclose(text.float().norm(dim=-1), torch.ones(len(SYN)), atol=1e-4)
        ):
            raise ValueError(f"Invalid CLIP classes or text prototypes at {weights}")
    return ckpt


def verify_predictions(folder, weights, uids):
    """Verify the complete ordered export and decoder before loading TRELLIS."""
    uids = list(uids)
    meta = read_json(folder / "manifest.json")
    ready = read_json(folder / "ready.json")
    subject = folder.parents[1]
    variant = meta.get("v4_mode")
    if meta.get("decoder_format") != DECODER_FORMAT:
        raise ValueError(f"Expected a V14 prediction at {folder}. Run v4-predict with V14 weights.")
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
        fields.update(sem_attn=(N_ROIS,), logits=(len(SYN),))
        if args.variant != "v144b":
            fields["app_attn"] = (N_ROIS,)
    if args.variant == "v143":
        fields.update(
            app_slot_attn=(4, N_ROIS),
            global_factor_attn=(GLOBAL + 1, 5),
            patch_factor_attn=(PATCHES, 5),
        )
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

    weights = args.out / args.variant / f"decoder_{args.steps}.pt"
    ckpt = load_decoder(weights, args.variant, args.steps)
    state, digest = load_bank(args)
    if (
        ckpt["bank"] != digest
        or ckpt["network"]["n_subjects"] != len(state["subjects"])
        or not set(args.subs) <= set(ckpt["subjects"]) <= set(state["subjects"])
    ):
        raise ValueError(f"Incompatible V14 decoder, bank or subjects at {weights}")
    decoder = fingerprint([weights])
    text = None if args.variant == "c2" else ckpt["text"].float().to(args.device)
    uids = [key.split("/")[1] for key in read_keys(args.data_root, "test")]
    if set(uids).intersection(key.split("/")[1] for key in state["refs"]):
        raise ValueError("Test UIDs overlap the G33 reference bank.")
    uids = uids[: args.limit or None]
    drop_roi = ROI_NAMES.index(args.drop_roi) if args.drop_roi is not None else None
    if args.variant == "v143":
        from train.v143 import IndependentDecoder

        decoder_class = IndependentDecoder
    elif args.variant == "v144b":
        from train.v144b import SemanticDecoder

        decoder_class = SemanticDecoder
    else:
        decoder_class = ROITokenDecoder
    model = decoder_class(state["bank_h"], state["bank_ok"], **ckpt["network"])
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
                    "decoder_format": DECODER_FORMAT,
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
