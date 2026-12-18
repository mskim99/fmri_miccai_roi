"""V4 trains the ROI decoder and TRELLIS Q/V LoRA for one subject or a group.

With precomputed conditions the decoder is omitted. With ROI profiles, DINO tokens
serve only as regression targets. The flow always sees the decoder prediction.
"""

import csv
import json
import math
import time
from functools import partial
from os.path import expanduser

import numpy as np
import torch
from torch.nn import functional as F

import preprocess
from train.run_io import fingerprint, log_line as _log, save_torch as _save_checkpoint
from train.g33_feat import TOKEN_SHAPE, split_for_v4
from train.model import autocast, inject_lora, merged_lora_weights
from train.v4_sampling import BalancedSampler
from train.v4_targets import LATENT_SHAPE, _read_array


def _split(args):
    """Use only the train manifest. Never pair files by intersecting directories."""
    keys = preprocess.read_keys(args.data_root, "train")
    uids = sorted(key.split("/")[1] for key in keys)
    if (args.data_root / "annotations/core_test_list.txt").exists():
        preprocess._exclude_test(args.data_root, uids)
    train, val = split_for_v4(uids, args.hold)
    sources = [(args.tokens, TOKEN_SHAPE), (args.z, LATENT_SHAPE)]
    profiles = getattr(args, "profiles", None)
    subjects = getattr(args, "shared_subjects", ())
    if subjects:
        if (
            len(subjects) < 2
            or list(subjects) != sorted(set(subjects))
            or not isinstance(profiles, dict)
            or set(profiles) != set(subjects)
            or not isinstance(args.g33_hash, dict)
            or set(args.g33_hash) != set(subjects)
        ):
            raise ValueError(
                "Expected aligned, sorted subjects, profiles and G33 manifests for shared V4"
            )
    profile_dirs = tuple(profiles[s] for s in subjects) if subjects else (profiles,)
    if profiles is not None:
        from train.roi_masks import N_ROIS

        keep = set(train)
        refs = [k for k in keys if k.split("/")[1] in keep]
        if len(refs) < 2 or list(args.refs) != refs:
            raise ValueError("G33 reference order or holdout differs from V4")
        sources.extend((folder, (N_ROIS, len(refs))) for folder in profile_dirs)
    # G33 still has the complete reference grid. First reproduce the original
    # split and check its columns, then remove unusable labelled rows only.
    excluded = getattr(args, "excluded_uids", ())
    if excluded:
        train = [u for u in train if u not in excluded]
        val = [u for u in val if u not in excluded]
        uids = [u for u in uids if u not in excluded]
        if not train:
            raise ValueError("No usable V4 training objects remain after ZIP exclusions.")
        _log(
            f"[V4] {args.subject} | 손상 OBJ 제외 {len(excluded)}개 | 학습 {len(train)}개 | 검증 {len(val)}개"
        )
    label = "ROI 프로파일·DINO 정답" if profiles is not None else "학습 토큰"
    _log(f"[V4] {args.subject} | {label} 및 형상 잠재 검사 | {len(uids)}개")
    for i, uid in enumerate(uids, 1):
        for folder, shape in sources:
            path = folder / f"{uid}.npy"
            array = _read_array(path)
            if folder in profile_dirs and array.dtype != np.float32:
                raise ValueError(f"Expected float32 ROI profile at {path}")
            if array.shape != shape or array.dtype.kind != "f" or not np.isfinite(array).all():
                raise ValueError(
                    f"Expected finite floating-point {shape} at {path}, got "
                    f"{array.shape} {array.dtype}"
                )
        if i % 250 == 0 or i == len(uids):
            _log(f"[V4] {args.subject} | 입력 검사 {i}/{len(uids)}")
    return train, val


def _batch(args, uids, subject_indices=None):
    def load(folder, per_row=False):
        arrays = []
        for i, uid in enumerate(uids):
            source = folder[args.shared_subjects[subject_indices[i]]] if per_row else folder
            arrays.append(_read_array(source / f"{uid}.npy"))
        return torch.from_numpy(np.stack(arrays)).to(device=args.device, dtype=torch.float32)

    profiles = None
    if getattr(args, "profiles", None) is not None:
        profiles = load(args.profiles, per_row=subject_indices is not None)
    return load(args.tokens), load(args.z), profiles


def _load_flow(args):
    from inference import _trellis_class

    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        raise ValueError("V4 requires CUDA for this device. Check trellis.python.")
    prefix = f"{expanduser(args.model).rstrip('/')}/ckpts/ss_flow_img_dit_L_16l8_fp16"
    _log(f"[V4] TRELLIS 형상 모델 로딩 | {prefix} | {args.device}")
    _trellis_class(args)
    from trellis import models

    flow = models.from_pretrained(prefix)
    flow.convert_to_fp32()
    flow.use_fp16, flow.dtype = False, torch.float32
    return flow.to(args.device)


def _flow_loss(flow, clean, cond, times, noise, *, per_sample=False):
    """Velocity matching with the TRELLIS noise floor and timestep scale."""
    sigma = 1e-5
    t = times.view(-1, 1, 1, 1, 1)
    noisy = (1 - t) * clean + (sigma + (1 - sigma) * t) * noise
    with autocast(clean.device):
        prediction = flow(noisy, times * 1000, cond)
    if prediction.shape != clean.shape:
        raise ValueError(f"V4 prediction shape {prediction.shape} differs from {clean.shape}")
    target = (1 - sigma) * noise - clean
    if per_sample:
        return (prediction.float() - target).square().flatten(1).mean(1)
    return F.mse_loss(prediction.float(), target)


def _losses(flow, decoder, args, uids, validation_rng=None, subject_indices=None):
    shared = subject_indices is not None
    tokens, clean, profiles = _batch(args, uids, subject_indices)
    parts = {}
    if decoder is None:
        cond = tokens
    else:
        from train.v4_decoder import branch_losses

        ids = (
            torch.tensor(subject_indices, device=args.device, dtype=torch.long) if shared else None
        )
        with autocast(args.device):
            cond = decoder(profiles, ids) if shared else decoder(profiles)
        cond = cond.float()
        parts["semantic"], parts["appearance"] = branch_losses(cond, tokens, per_sample=shared)

    count = len(uids)
    if validation_rng is None:
        # Classifier-free guidance conditioning and jitter apply to the flow
        # only. The two branch losses use the original, uncorrupted prediction.
        if args.tok_noise:
            scale = (
                args.tok_noise * cond.detach().norm(dim=-1, keepdim=True) / math.sqrt(cond.size(-1))
            )
            cond = cond + torch.randn_like(cond) * scale
        drop = torch.rand(count, device=args.device) < args.p_uncond
        cond = cond.masked_fill(drop[:, None, None], 0)
        times = torch.sigmoid(torch.randn(count, device=args.device) + 1)
        noise = torch.randn_like(clean)
    else:
        times = torch.sigmoid(torch.randn(count, generator=validation_rng) + 1).to(args.device)
        noise = torch.randn(clean.shape, generator=validation_rng).to(args.device)

    parts["flow"] = _flow_loss(flow, clean, cond, times, noise, per_sample=shared)
    loss = parts["flow"]
    if decoder is not None:
        loss = loss + args.sem_weight * parts["semantic"] + args.app_weight * parts["appearance"]
    return {"loss": loss, **parts}


def _mean_metrics(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def _metric_rows(values):
    # A single transfer for all loss components, without retaining the graph.
    rows = torch.stack([v.detach().reshape(-1) for v in values.values()], dim=1).tolist()
    return [dict(zip(values, row)) for row in rows]


@torch.no_grad()
def _validate(flow, decoder, args, uids):
    subjects = getattr(args, "shared_subjects", ())
    flow.eval()
    if decoder is not None:
        decoder.eval()
    per_subject = []
    size = args.bs if subjects else 1
    for sid in range(len(subjects) or 1):
        # Identical fixed noise for each subject, independent of the training RNG.
        rng = torch.Generator().manual_seed(123)
        losses = []
        for i in range(0, len(uids), size):
            batch = uids[i : i + size]
            indices = [sid] * len(batch) if subjects else None
            values = _losses(
                flow, decoder, args, batch, validation_rng=rng, subject_indices=indices
            )
            losses.extend(_metric_rows(values))
        per_subject.append(_mean_metrics(losses))
    flow.train()
    if decoder is not None:
        decoder.train()
    mean = _mean_metrics(per_subject)
    mean.update({f"loss_{sub}": stat["loss"] for sub, stat in zip(subjects, per_subject)})
    if not all(math.isfinite(v) for v in mean.values()):
        raise ValueError("Non-finite V4 validation loss")
    return mean


def _export(args, step, flow, adapters, decoder):
    # gen --ss_ft expects replacement matrices. Raw low-rank factors are separate.
    out = args.out
    merged = {f"fm.{k}": v for k, v in merged_lora_weights(flow).items()}
    _save_checkpoint(merged, out / f"ft_{step}.pt")
    factors = {f"fm.{k}": v.detach().cpu() for k, v in adapters.items()}
    _save_checkpoint(factors, out / f"lora_{step}.pt")
    state = {"online": factors}
    if decoder is not None:
        state["decoder"] = {k: v.detach().cpu() for k, v in decoder.state_dict().items()}
        subjects = getattr(args, "shared_subjects", ())
        identity = (
            {
                "format": "g33-roi-shared-decoder-v1",
                "subjects": list(subjects),
                "g33_hashes": args.g33_hash,
            }
            if subjects
            else {
                "format": "g33-roi-decoder-v1",
                "subject": args.subject,
                "g33_hash": args.g33_hash,
            }
        )
        _save_checkpoint(
            {
                **identity,
                "step": step,
                "refs": list(args.refs),
                "ft_hash": fingerprint([out / f"ft_{step}.pt"]),
                "width": args.decoder_width,
                "model": state["decoder"],
            },
            out / f"decoder_{step}.pt",
        )
    return state


def _settings(args, train, val):
    # The stopping step and reporting intervals may change when extending a run.
    keys = (
        "subject",
        "bs",
        "accum",
        "lr",
        "rank",
        "alpha",
        "tok_noise",
        "p_uncond",
        "seed",
        "grad_ckpt",
        "hold",
    )
    extra = {}
    if getattr(args, "profiles", None) is not None:
        keys += ("decoder_width", "decoder_lr", "sem_weight", "app_weight", "g33_hash")
        extra = {"refs": list(args.refs)}
        if getattr(args, "shared_subjects", ()):
            extra["shared_subjects"] = list(args.shared_subjects)
            extra["profiles"] = {s: str(d.resolve()) for s, d in args.profiles.items()}
        else:
            extra["profiles"] = str(args.profiles.resolve())
    return {
        **extra,
        **{k: getattr(args, k) for k in keys},
        "train": train,
        "val": val,
        "tokens": str(args.tokens.resolve()),
        "z": str(args.z.resolve()),
        "model": str(args.model),
        "device": str(args.device),
    }


def train_v4(args):
    """Fit one set of weights, optionally from a balanced stream of subjects."""
    subjects = getattr(args, "shared_subjects", ())
    roi = getattr(args, "profiles", None) is not None
    if roi and (
        not isinstance(args.decoder_width, int)
        or args.decoder_width < 2
        or not 0 < args.decoder_lr < math.inf
        or not all(0 <= w < math.inf for w in (args.sem_weight, args.app_weight))
    ):
        raise ValueError("Invalid V4 decoder width, learning rate or loss weights")
    if min(args.steps, args.bs, args.accum, args.rank, args.val_every, args.log_every) < 1:
        raise ValueError("V4 step counts, batch size, accumulation and rank must be positive")
    if args.save_every < 0 or not (0 < args.lr < math.inf and 0 < args.alpha < math.inf):
        raise ValueError("Invalid V4 save interval, learning rate or LoRA alpha")
    if not (0 <= args.p_uncond <= 1 and 0 <= args.hold < 1 and 0 <= args.tok_noise < math.inf):
        raise ValueError("Invalid V4 dropout, holdout fraction or token noise")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    latest, metrics = out / "state_latest.pt", out / "train_log.csv"
    if not args.resume and (latest.exists() or metrics.exists() or any(out.glob("ft_*.pt"))):
        raise FileExistsError(f"V4 output already exists in {out}. Resume or use a new folder.")
    train, val = _split(args)
    settings = _settings(args, train, val)
    state = None
    start = 0
    final = out / f"ft_{args.steps}.pt"
    if args.resume and latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["settings"] != settings:
            raise ValueError("V4 subject, training inputs or settings differ from the checkpoint")
        start = state["step"]
        if start > args.steps:
            raise ValueError(f"V4 checkpoint at step {start} exceeds requested {args.steps}")
        exports = [final, out / f"lora_{start}.pt"]
        if roi:
            exports.append(out / f"decoder_{start}.pt")
        if start == args.steps and all(path.is_file() for path in exports):
            _log(f"[V4] {args.subject} | 학습 완료 상태 유지 | {final}")
            return final

    torch.manual_seed(args.seed)
    flow = _load_flow(args).train()
    adapters = inject_lora(flow, args.rank, args.alpha)
    if args.grad_ckpt:
        from torch.utils.checkpoint import checkpoint

        for block in flow.blocks:
            block.forward = partial(checkpoint, block.forward, use_reentrant=False)
    decoder = None
    groups = [{"params": list(adapters.values()), "lr": args.lr}]
    if roi:
        from train.v4_decoder import ROITokenDecoder

        decoder = (
            ROITokenDecoder(len(args.refs), width=args.decoder_width, n_subjects=len(subjects))
            .to(args.device)
            .train()
        )
        if subjects:
            private = sum(
                p.numel() for name, p in decoder.named_parameters() if name.endswith("subject_film")
            )
            common = sum(p.numel() for p in decoder.parameters()) - private
            lora = sum(p.numel() for p in adapters.values())
            _log(
                f"[V4 SHARED] 피험자 {len(subjects)}명 | 공통 decoder {common:,} · LoRA {lora:,} | 피험자당 ROI FiLM {private // len(subjects):,}"
            )
        groups.append({"params": list(decoder.parameters()), "lr": args.decoder_lr})
        _log(
            f"[V4] {args.subject} | ROI 참조 {len(args.refs)}개 | 두 분기 공동 학습 "
            f"| decoder_lr={args.decoder_lr} | semantic={args.sem_weight} appearance={args.app_weight}"
        )
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.0)
    cuda = torch.device(args.device).type == "cuda"
    remaining = []
    batch_size = min(args.bs, len(train) * (len(subjects) or 1))
    sampler = BalancedSampler(len(subjects), len(train), args.seed) if subjects else None
    counts = [0] * len(subjects)
    if state is not None:
        if sampler is not None:
            sampler.load_state_dict(state.get("sampler"))
            counts = state.get("subject_counts", [])
            if (
                len(counts) != len(subjects)
                or any(type(n) is not int or n < 0 for n in counts)
                or max(counts) - min(counts) > 1
                or sum(counts) != sampler.drawn
                or sampler.drawn != start * batch_size * args.accum
            ):
                raise ValueError(
                    "V4 subject counts or sampler position disagree with the checkpoint step"
                )
        if set(state["online"]) != {f"fm.{name}" for name in adapters}:
            raise ValueError("V4 checkpoint has incompatible LoRA keys")
        with torch.no_grad():
            for name, param in adapters.items():
                param.copy_(state["online"][f"fm.{name}"])
        if decoder is not None:
            decoder.load_state_dict(state["decoder"], strict=True)
        if start == args.steps:
            _export(args, start, flow, adapters, decoder)
            return final
        opt.load_state_dict(state["opt"])
        remaining = state["remaining"]
        torch.set_rng_state(state["rng_cpu"])
        if cuda:
            torch.cuda.set_rng_state(state["rng_cuda"], device=args.device)
        del state
        _log(f"[V4] {args.subject} | {latest} | step {start + 1}부터 재개")
    _log(
        f"[V4] {args.subject} | 학습 {len(train)}개 · 검증 {len(val)}개 | "
        f"Q/V LoRA rank={args.rank} alpha={args.alpha} | lr={args.lr} | "
        f"배치 {batch_size} × 누적 {args.accum} | {args.steps} step"
    )
    (out / "val_uids.json").write_text(json.dumps(val), encoding="utf-8")

    # Discard any progress logged after the last complete checkpoint on interruption.
    rows = []
    if start and metrics.is_file():
        with metrics.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            next(reader, None)
            rows = [row for row in reader if row and row[0].isdigit() and int(row[0]) <= start]
    with metrics.open("w", encoding="utf-8", newline="") as stream:
        columns = ["step", "loss", "val_loss", "grad_norm", "lr", "sec_per_step", "max_mem_gb"]
        if roi:
            columns += [
                "flow",
                "semantic",
                "appearance",
                "decoder_lr",
                "decoder_grad_norm",
                "val_flow",
                "val_semantic",
                "val_appearance",
            ]
        for sub in subjects:
            columns += [f"loss_{sub}", f"val_loss_{sub}", f"seen_{sub}"]
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)

        def report(step, metrics, validation=None):
            row = {"step": step, "lr": args.lr, **metrics}
            if roi:
                row["decoder_lr"] = args.decoder_lr
            if validation:
                row.update({f"val_{k}": v for k, v in validation.items()})
            row.update({f"seen_{sub}": count for sub, count in zip(subjects, counts)})
            writer.writerow([row.get(k) for k in columns])
            stream.flush()
            fields = ["loss"]
            if roi:
                fields += ["flow", "semantic", "appearance"]
            details = " | ".join(
                f"{k}={row[k]:.6f}" for k in [*fields, *("val_" + f for f in fields)] if k in row
            )
            if metrics:
                details += f" | grad_norm={row['grad_norm']:.4f}"
                if roi:
                    details += f" | decoder_grad_norm={row['decoder_grad_norm']:.4f}"
                details += f" | {row['sec_per_step']:.2f}s/step | {row['max_mem_gb']:.1f} GB"
            for sub in subjects:
                details += f" | {sub} seen={row['seen_' + sub]}"
                for field in ("loss", "val_loss"):
                    key = f"{field}_{sub}"
                    if key in row:
                        details += f" {field}={row[key]:.6f}"
            _log(f"[V4] {args.subject} | step {step}/{args.steps} | {details}")

        if not start and val:
            report(0, {}, _validate(flow, decoder, args, val))
        stream.flush()
        began = time.monotonic()
        losses = []
        by_subject = {sub: [] for sub in subjects}
        for step in range(start + 1, args.steps + 1):
            opt.zero_grad(set_to_none=True)
            for _ in range(args.accum):
                if sampler is not None:
                    subject_ids, indices = zip(*sampler.draw(batch_size))
                else:
                    subject_ids = None
                    if len(remaining) < batch_size:
                        remaining = torch.randperm(len(train)).tolist()
                    indices, remaining = remaining[:batch_size], remaining[batch_size:]
                values = _losses(
                    flow, decoder, args, [train[i] for i in indices], subject_indices=subject_ids
                )
                loss = values["loss"].mean()
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite V4 training loss at step {step}")
                (loss / args.accum).backward()
                batch_rows = _metric_rows(values)
                losses.extend(batch_rows)
                if subject_ids is not None:
                    for sid, row in zip(subject_ids, batch_rows):
                        by_subject[subjects[sid]].append(row["loss"])
                        counts[sid] += 1
            grad = torch.nn.utils.clip_grad_norm_(adapters.values(), 1.0, error_if_nonfinite=True)
            if decoder is not None:
                dec_grad = torch.nn.utils.clip_grad_norm_(
                    decoder.parameters(), 1.0, error_if_nonfinite=True
                )
            opt.step()
            last = step == args.steps
            save = last or (args.save_every and step % args.save_every == 0)
            validate = val and (last or step % args.val_every == 0)
            if step == 1 or step % args.log_every == 0 or save or validate:
                valid = _validate(flow, decoder, args, val) if validate else None
                metrics = _mean_metrics(losses)
                metrics["sec_per_step"] = (time.monotonic() - began) / (step - start)
                metrics["max_mem_gb"] = (
                    torch.cuda.max_memory_allocated(args.device) / 2**30 if cuda else 0.0
                )
                metrics["grad_norm"] = grad.item()
                if decoder is not None:
                    metrics["decoder_grad_norm"] = dec_grad.item()
                for sub, sub_losses in by_subject.items():
                    if sub_losses:
                        metrics[f"loss_{sub}"] = float(np.mean(sub_losses))
                        sub_losses.clear()
                report(step, metrics, valid)
                losses.clear()
            if save:
                weights = _export(args, step, flow, adapters, decoder)
                # Commit the completed exports and unconsumed permutation atomically.
                _save_checkpoint(
                    {
                        "step": step,
                        "settings": settings,
                        **weights,
                        "opt": opt.state_dict(),
                        "remaining": remaining,
                        **(
                            {"sampler": sampler.state_dict(), "subject_counts": counts}
                            if sampler
                            else {}
                        ),
                        "rng_cpu": torch.get_rng_state(),
                        "rng_cuda": torch.cuda.get_rng_state(args.device) if cuda else None,
                    },
                    latest,
                )
                extra = f" · decoder_{step}.pt" if roi else ""
                _log(f"[V4] 저장 | {out}/ft_{step}.pt · lora_{step}.pt{extra} · state_latest.pt")
    return final
