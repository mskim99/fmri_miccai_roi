"""Convert test ROI profiles to TRELLIS conditions using the matching V4 decoder."""

import json

import numpy as np

from preprocess import is_component, read_keys
from train.g33_feat import TOKEN_SHAPE, _save_token, _valid_token, split_for_v4
from train.roi_masks import N_ROIS, ROI_NAMES
from train.run_io import fingerprint, log_line, record_run, write_report
from train.v4_targets import _read_array


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _subject_index(subjects, target):
    """Use the training order even when predicting for a subset of subjects."""
    if (
        not isinstance(subjects, list)
        or not all(isinstance(s, str) and is_component(s) and "," not in s for s in subjects)
        or subjects != sorted(set(subjects))
        or target not in subjects
    ):
        raise ValueError(f"Invalid shared V4 subject list or missing subject {target!r}.")
    return subjects.index(target)


def verify_predictions(folder, weights, uids):
    """Reject a partial export or mismatched generation inputs before loading TRELLIS."""
    meta = _read_json(folder / "manifest.json")
    ready = _read_json(folder / "ready.json")
    decoder = weights.with_name(f"decoder_{meta['step']}.pt")
    subject = folder.parents[1]
    mode = meta.get("v4_mode", "individual")
    shared = mode == "shared"
    expected_v4 = subject.parent / "v4_shared" if shared else subject / "v4"
    if (
        meta["uids"] != uids
        or meta["subject"] != subject.name
        or mode not in ("individual", "shared")
        or shared != folder.parent.name.startswith("shared_step_")
        or weights.parent != expected_v4
        or (
            shared
            and meta.get("subject_index") != _subject_index(meta.get("subjects"), subject.name)
        )
        or weights.name != f"ft_{meta['step']}.pt"
        or meta["ft_hash"] != fingerprint([weights])
        or meta["decoder"] != fingerprint([decoder])
        or ready["manifest"] != fingerprint([folder / "manifest.json"])
        or list(ready["tokens"]) != uids
        or any(ready["tokens"][u] != fingerprint([folder / "tokens" / f"{u}.npy"]) for u in uids)
    ):
        raise ValueError(
            f"Inconsistent V4 export at {folder}. Run v4-predict with matching weights."
        )


def _read_profile(folder, uid, k):
    path = folder / f"{uid}.npy"
    p = _read_array(path)
    if p.shape != (N_ROIS, k) or p.dtype != np.float32 or not np.isfinite(p).all():
        raise ValueError(f"Expected finite float32 [{N_ROIS},{k}] at {path}")
    return p


def predict(args, meta):
    import torch
    from train.v4_decoder import ROITokenDecoder

    if (
        meta.get("format") != "g33-roi-v1"
        or meta.get("source") != "roi"
        or meta.get("roi_names") != list(ROI_NAMES)
        or meta.get("subject") != args.subject
    ):
        raise ValueError("v4-predict needs the matching subject's six G33 ROI profiles.")
    train = read_keys(args.data_root, "train")
    ids = [key.split("/")[1] for key in train]
    selected = set(split_for_v4(ids, meta["hold"])[0])
    refs = [k for k in train if k.split("/")[1] in selected]
    test = [key.split("/")[1] for key in read_keys(args.data_root, "test")]
    if refs != meta["refs"] or set(ids).intersection(test):
        raise ValueError("Inconsistent G33 reference order, holdout or overlapping test UIDs.")
    uids = test[: args.limit or None]
    weights = args.v4 / f"ft_{args.steps}.pt"
    path = args.v4 / f"decoder_{args.steps}.pt"
    log_line(f"[V4 PRED] {args.subject} | step {args.steps} | 시험 {len(uids)}개 | 체크포인트 확인")
    expected = dict(
        subject=args.subject,
        step=args.steps,
        refs=refs,
        g33_hash=fingerprint([args.g33 / "manifest.json"]),
        ft_hash=fingerprint([weights]),
    )
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    shared = getattr(args, "v4_mode", "individual") == "shared"
    if shared:
        if ckpt.get("format") != "g33-roi-shared-decoder-v1":
            raise ValueError(f"Expected shared V4 decoder at {path}. Check --v4-mode.")
        subjects = ckpt.get("subjects")
        index = _subject_index(subjects, args.subject)
        hashes = ckpt.get("g33_hashes")
        # Other subjects' profiles and manifests are not required for inference.
        matches = (
            isinstance(hashes, dict)
            and set(hashes) == set(subjects)
            and hashes[args.subject] == expected["g33_hash"]
            and all(ckpt.get(k) == expected[k] for k in ("step", "refs", "ft_hash"))
        )
        expected.update(v4_mode="shared", subjects=subjects, subject_index=index)
    else:
        matches = ckpt.get("format") == "g33-roi-decoder-v1" and all(
            ckpt.get(key) == value for key, value in expected.items()
        )
    if not matches:
        raise ValueError(
            f"V4 decoder does not match the G33 Bank, subject, --v4-mode or ft checkpoint at {path}"
        )
    profiles = args.g33 / "test/profiles"
    record_run(
        args.out,
        {
            **expected,
            "uids": uids,
            "decoder": fingerprint([path]),
            "profiles": fingerprint(profiles / f"{uid}.npy" for uid in uids),
        },
    )
    folder = args.out / "tokens"
    folder.mkdir(exist_ok=True)
    ready = args.out / "ready.json"
    manifest = fingerprint([args.out / "manifest.json"])
    last = _read_json(ready) if ready.is_file() and args.resume else {}
    previous = last.get("tokens", {}) if last.get("manifest") == manifest else {}
    done, todo = {}, []
    for uid in uids:
        token = folder / f"{uid}.npy"
        if (
            args.resume
            and uid in previous
            and _valid_token(token)
            and fingerprint([token]) == previous[uid]
        ):
            done[uid] = previous[uid]
        else:
            todo.append(uid)
    if todo:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA unavailable. Use v4-predict --device cpu or --g33-device cpu.")
        model = ROITokenDecoder(
            len(refs), width=ckpt["width"], n_subjects=len(subjects) if shared else 0
        )
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval().requires_grad_(False).to(args.device)
        with torch.inference_mode():
            for start in range(0, len(todo), args.bs):
                batch = todo[start : start + args.bs]
                inputs = np.stack([_read_profile(profiles, uid, len(refs)) for uid in batch])
                profiles_batch = torch.from_numpy(inputs).to(args.device)
                if shared:
                    subject_ids = torch.full(
                        (len(batch),), index, dtype=torch.long, device=profiles_batch.device
                    )
                    tokens = model(profiles_batch, subject_ids)
                else:
                    tokens = model(profiles_batch)
                tokens = tokens.half().cpu().numpy()
                if tokens.shape != (len(batch), *TOKEN_SHAPE) or not np.isfinite(tokens).all():
                    raise ValueError(f"Invalid V4 prediction for {batch}")
                for uid, token in zip(batch, tokens):
                    dest = folder / f"{uid}.npy"
                    _save_token(dest, token)
                    done[uid] = fingerprint([dest])
                log_line(f"[V4 PRED] {args.subject} | 조건 토큰 {len(done)}/{len(uids)}")
    write_report(ready, {"manifest": manifest, "tokens": {u: done[u] for u in uids}})
    log_line(f"[V4 PRED] 예측 {len(todo)}개 | 재사용 {len(uids) - len(todo)}개 | {folder}")
