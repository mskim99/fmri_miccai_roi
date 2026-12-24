"""Single-run V15 training. No generation dependency or cross-experiment loading."""

from __future__ import annotations

import csv
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import time

import torch
import torch.nn.functional as F

from train.run_io import log_line, read_json, save_torch, write_report
from train.v4_sampling import BalancedSampler
from train.v15_cache import prepare_cache, validate_inputs
from train.v15_model import V15Model
from train.v15_targets import Targets

FORMAT = "roi-prism-v15-v1"


def _settings(a, refs, held):
    return dict(
        format=FORMAT,
        refs=refs,
        held=held,
        **{
            k: getattr(a, k)
            for k in (
                "variant",
                "subjects",
                "steps",
                "bs",
                "accum",
                "seed",
                "bank_warmup",
                "joint_start",
                "lr",
                "hold",
                "bf16",
            )
        },
    )


def check_run(a, refs, held):
    root = a.out
    if not a.resume:
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise FileExistsError(
                f"V15 requires a fresh run directory: {root}. "
                "Choose another --out parent or explicitly --resume this run."
            )
        return
    for name in ("manifest.json", "state_latest.pt", "roi_bank/bank.json", "v15_prototypes.pt"):
        if not (root / name).is_file():
            raise FileNotFoundError(f"Missing {root / name}. Resume accepts only the same V15 run.")
    if read_json(root / "manifest.json")["settings"] != _settings(a, refs, held):
        raise ValueError(
            "Resume mismatch: variant, subjects, UID split or training schedule changed."
        )


def phase_of(a, step):
    if step <= a.bank_warmup:
        return 1
    return 2 if step < a.joint_start else 3


def _lr(a, step):
    warmup = max(1, min(500, a.steps // 10))
    return a.lr * min(1.0, step / warmup) * 0.5 * (1 + math.cos(math.pi * (step - 1) / a.steps))


def _inputs(a, frames, pairs, *, held=False):
    device = a.device
    ids = torch.tensor(pairs, dtype=torch.long, device=device)
    idx = torch.full_like(ids[:, 1], -1) if held else ids[:, 1]
    return frames.batch(pairs).to(device, dtype=torch.float32), ids[:, 0], idx


@torch.no_grad()
def _seed(a, model, frames, refs):
    model.eval()
    model.set_stats(frames.mean, frames.sd)
    for si, name in enumerate(a.subjects):
        for i in range(0, len(refs), a.g33_bs):
            end = min(i + a.g33_bs, len(refs))
            pairs = [(si, j) for j in range(i, end)]
            model.seed_bank(*_inputs(a, frames, pairs))
            if not i or end == len(refs) or i % (10 * a.g33_bs) == 0:
                log_line(f"[V15 G33] {name} | seeding {end}/{len(refs)}")
    _check_bank(model)
    save_torch(
        dict(
            format=FORMAT,
            variant=a.variant,
            refs=refs,
            subjects=a.subjects,
            bank_h=model.bank_h,
            match_h=model.match_h,
            masks=model.masks,
            identity=frames.identity,
        ),
        a.bank_dir / "initial.pt",
    )


def _check_bank(model):
    if not (
        model.bank_ok.all() and model.bank_h.isfinite().all() and model.match_h.isfinite().all()
    ):
        raise ValueError("Incomplete or non-finite G33 references")


def _loss(out, batch, subjects, prototypes):
    # Original S3 token, semantic, subject and appearance objectives in FP32.
    pred = out["cond_tokens"].float()
    gt = batch["cond_tokens"].float()
    tok_mse = F.mse_loss(pred, gt)
    tok_cos = (1 - F.cosine_similarity(pred, gt, dim=-1)).mean()
    logits = out["sem_clip"].float() @ prototypes.T / 0.07
    proto = F.cross_entropy(logits, batch["cls"])
    proto_acc = (logits.argmax(-1) == batch["cls"]).float().mean()
    mask = batch["app_ok"].float()[:, None]
    app = ((out["app"].float() - batch["app"]).square() * mask).sum() / (mask.sum() * 2).clamp_min(
        1
    )
    subj_logits = out["subj_logit"].float()
    subj = F.cross_entropy(subj_logits, subjects)
    subj_acc = (subj_logits.argmax(-1) == subjects).float().mean()
    total = tok_mse + tok_cos + proto + app + 0.1 * subj
    return dict(
        total=total,
        tok_mse=tok_mse,
        tok_cos=tok_cos,
        proto=proto,
        proto_acc=proto_acc,
        app=app,
        subj=subj,
        subj_acc=subj_acc,
        w_max=out["w_max"],
        w_ent=out["w_ent"],
        tau=out["tau"],
    )


def _step(a, model, frames, targets, prototypes, phase, batches, amp):
    totals = None
    n = 0
    for pairs in batches:
        x, si, idx = _inputs(a, frames, pairs, held=not model.training)
        batch = {k: t.to(a.device) for k, t in targets.batch(pairs).items()}
        # Evaluate in FP32. The native attention fast path can bypass autocast.
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and model.training):
            out = model(x, si, idx, phase)
        loss = _loss(out, batch, si, prototypes)
        metrics = torch.stack([v.detach() for v in loss.values()])
        if not torch.isfinite(metrics).all():
            raise FloatingPointError(f"Nonfinite loss for {pairs} in phase {phase}")
        if model.training:
            (loss["total"] / a.accum).backward()
            model.update_bank(out, si, idx)
        values = metrics * len(pairs)
        totals = values if totals is None else totals + values
        n += len(pairs)
        del out
    return dict(zip(loss, (totals / n).tolist()))


def _write_csv(root, history):
    tmp = root / ".train_log.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    tmp.replace(root / "train_log.csv")


def _initialize(a, refs, held, amp):
    targets = Targets(a, refs, held)
    frames = prepare_cache(a, refs, held)
    manifest = dict(
        settings=_settings(a, refs, held), bank=frames.identity, targets=targets.identity, amp=amp
    )
    if a.resume:
        if read_json(a.out / "manifest.json") != manifest:
            raise ValueError("V15 manifest mismatch. G33, DINO, targets or precision changed.")
    else:
        write_report(a.out / "manifest.json", manifest)
    # The initialization is identical whether the frozen ViT was loaded or cached.
    torch.manual_seed(a.seed)
    model = V15Model(a.variant, a.subjects, refs, frames.masks).to(a.device)
    if not a.resume:
        _seed(a, model, frames, refs)
    return targets, frames, model, manifest


def train(a, refs, held):
    check_run(a, refs, held)
    validate_inputs(a, refs, held)
    root = a.out
    cuda = a.device != "cpu"
    amp = a.bf16 and cuda and torch.cuda.is_bf16_supported()
    if a.resume:
        targets, frames, model, manifest = _initialize(a, refs, held, amp)
    else:
        # Publish only a complete, fresh initialization. A failed target or encoder
        # check leaves no half-written experiment that would prevent a retry.
        root.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root.parent, prefix="." + root.name + "-") as tmp:
            staged = copy(a)
            staged.out = Path(tmp)
            staged.bank_dir = staged.out / "roi_bank"
            targets, frames, model, manifest = _initialize(staged, refs, held, amp)
            staged.out.rename(root)
    prototypes = targets.prototypes.to(a.device)
    sampler = BalancedSampler(len(a.subjects), len(refs), a.seed)
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p is not model.bank_t]},
            {"params": [model.bank_t], "weight_decay": 0.0},
        ],
        lr=a.lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    latest = root / "state_latest.pt"
    start = 0
    history = []
    if a.resume:
        state = torch.load(str(latest), map_location="cpu", weights_only=True)
        if state["manifest"] != manifest:
            raise ValueError("Wrong V15 checkpoint for this run")
        model.load_state_dict(state["model"], strict=True)
        _check_bank(model)
        opt.load_state_dict(state["optimizer"])
        sampler.load_state_dict(state["sampler"])
        torch.set_rng_state(state["rng"])
        if cuda:
            torch.cuda.set_rng_state(state["cuda_rng"], device=a.device)
        start, history = state["step"], state["history"]
        del state
        if not 0 < start <= a.steps or sampler.drawn != start * a.bs * a.accum:
            raise ValueError("Invalid V15 step or sampler cursor")
        _write_csv(root, history)
        log_line(f"[V15] Resumed {latest} at step={start}/{a.steps}")
    log_line(
        f"[V15] {a.variant} | bf16={amp} | {sum(p.numel() for p in model.parameters()):,} trainable parameters"
    )
    last = time.monotonic()
    last_step = start
    for step in range(start + 1, a.steps + 1):
        phase = phase_of(a, step)
        lr = _lr(a, step)
        for group in opt.param_groups:
            group["lr"] = lr
        model.train()
        opt.zero_grad(set_to_none=True)
        metrics = _step(
            a,
            model,
            frames,
            targets,
            prototypes,
            phase,
            (sampler.draw(a.bs) for _ in range(a.accum)),
            amp,
        )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        save = step % a.save_every == 0 or step == a.steps
        validate = held and a.val_every and (step % a.val_every == 0 or step == a.steps)
        if (
            save
            or validate
            or step % a.log_every == 0
            or step in (start + 1, a.bank_warmup + 1, a.joint_start)
        ):
            now = time.monotonic()
            sec = (now - last) / (step - last_step)
            last, last_step = now, step
            rows = [("train", metrics)]
            if validate:
                model.eval()
                pairs = [
                    (s, i)
                    for s in range(len(a.subjects))
                    for i in range(len(refs), len(refs) + len(held))
                ]
                with torch.no_grad():
                    rows.append(
                        (
                            "val",
                            _step(
                                a,
                                model,
                                frames,
                                targets,
                                prototypes,
                                phase,
                                (pairs[j : j + a.bs] for j in range(0, len(pairs), a.bs)),
                                False,
                            ),
                        )
                    )
            for split, stats in rows:
                row = dict(step=step, phase=phase, split=split, **stats, lr=lr, sec_per_step=sec)
                history.append(row)
                log_line(
                    f"[V15 {a.variant} P{phase}] {split} {step}/{a.steps} | "
                    + " ".join(f"{k}={v:.5g}" for k, v in stats.items())
                    + f" | {sec:.2f}s/step"
                )
            _write_csv(root, history)
        if save or step == 1:
            bundle = dict(manifest=manifest, model=model.state_dict(), step=step, phase=phase)
            if save:
                save_torch(bundle, root / f"decoder_{step}.pt")
            save_torch(
                dict(
                    **bundle,
                    optimizer=opt.state_dict(),
                    sampler=sampler.state_dict(),
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(a.device) if cuda else None,
                    history=history,
                ),
                latest,
            )
            log_line(
                f"[V15 SAVE] step={step} | {latest}" + (f" | decoder_{step}.pt" if save else "")
            )
