"""Shared ROI-to-DINO trainer with optional CLIP heads and D flow objective."""

from __future__ import annotations

import csv
import hashlib
from math import isfinite
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from preprocess import _exclude_test, read_keys
from train.flow import adapter_state, build_flow, flow_loss, load_adapter_state
from train.g33_bank import load_bank, load_queries
from train.g33_feat import TOKEN_SHAPE, split_for_v4
from train.run_io import fingerprint, log_line, record_run, save_torch, write_report
from train.v4_decoder import ROITokenDecoder, branch_losses
from train.v4_sampling import BalancedSampler


def _held_queries(args, bank, digest, val):
    if not val:
        return None, None
    data = np.stack(
        [load_queries(args.out / sub / "g33", sub, bank, digest, "train", val) for sub in args.subs]
    )
    return torch.from_numpy(data), hashlib.sha256(data).hexdigest()


class _Targets:
    """Share DINO targets across subjects and transfer only the selected fp16 rows."""

    def __init__(self, args, bank, digest):
        keys = read_keys(args.data_root, "train")
        train, val = split_for_v4([k.split("/")[1] for k in keys], args.hold)
        _exclude_test(args.data_root, train + val)
        selected = set(train)
        refs = [k for k in keys if k.split("/")[1] in selected]
        if bank["refs"] != refs:
            raise ValueError("Bank and V4 split differ. Use the original --hold and annotations.")
        self.train, self.val = train, val
        self.holdout, self.val_hash = _held_queries(args, bank, digest, val)
        self.device = args.device
        self.peers = torch.tensor([bank["subjects"].index(s) for s in args.subs])
        col = {k.split("/")[1]: i for i, k in enumerate(refs)}
        self.columns = torch.tensor([col[u] for u in train])
        self.bank = bank["bank_h"]
        self.clip_path = None
        if args.variant != "c2":
            from train.clip_targets import load_clip

            self.clip_path = args.out / "clip/targets.pt"
            clip = load_clip(self.clip_path, train, val)
            self.text, self.classes = clip["text"], clip["classes"]
            self.prototypes = self.text.to(args.device)
            self.labels = clip["labels"]
            self.app = F.normalize(clip["appearance"], dim=1)
            self.valid = clip["app_valid"]
        self.paths = [args.dino / f"{uid}.npy" for uid in train + val]
        self.zgt = None
        self.zgt_hash = None
        self.flow_mask = None
        self.skipped = []
        if args.variant == "cd":
            from train.shape_targets import load_shapes

            self.zgt, self.zgt_hash, mask = load_shapes(args, train + val)
            if not mask.all():
                self.flow_mask = mask
                self.skipped = [uid for uid, ok in zip(train + val, mask) if not ok]
                log_line(f"[V4] 손상된 OBJ {len(self.skipped)}개는 D 손실만 제외합니다.")
        self.cached = None
        if args.cache_dino:
            log_line(
                f"[V4] DINO CPU 캐시 | {len(self.paths)}개 | {len(self.paths) * np.prod(TOKEN_SHAPE) * 2 / 2**30:.2f} GiB"
            )
            self.cached = torch.empty((len(self.paths), *TOKEN_SHAPE), dtype=torch.float16)
            for j in range(len(self.paths)):
                self.cached[j].copy_(self._read(j))
            if getattr(args, "dino_on_gpu", False):
                log_line(f"[V4] DINO 캐시를 {args.device}에 상주시킵니다.")
                self.cached = self.cached.to(args.device)

    def _read(self, index):
        path = self.paths[index]
        row = np.load(path, allow_pickle=False)
        if row.shape != TOKEN_SHAPE or row.dtype != np.float16 or not np.isfinite(row).all():
            raise ValueError(f"Expected a finite float16 DINO target {TOKEN_SHAPE} at {path}")
        return torch.from_numpy(row)

    def batch(self, pairs, validation=False):
        si, oi = torch.tensor(pairs, dtype=torch.long).unbind(1)
        subject = self.peers[si]
        if validation:
            query = self.holdout[si, oi]
            excluded = torch.full_like(si, -1)
            oi = oi + len(self.train)
        else:
            excluded = self.columns[oi]
            query = self.bank[subject, excluded]
        tokens = (
            self.cached.index_select(0, oi.to(self.cached.device))
            if self.cached is not None
            else torch.stack([self._read(i) for i in oi.tolist()])
        )
        values = tuple(
            t.to(self.device, non_blocking=True) for t in (query, subject, excluded, tokens)
        )
        targets = None
        if self.clip_path is not None:
            targets = tuple(
                t[oi].to(self.device, non_blocking=True)
                for t in (self.labels, self.app, self.valid)
            )

        latent, active = None, None
        if self.zgt is not None:
            if self.flow_mask is not None:
                valid_idx = self.flow_mask[oi].nonzero(as_tuple=True)[0]
                oi = oi[valid_idx]
                active = valid_idx.to(self.device)
            latent = self.zgt[oi].to(self.device, non_blocking=True)
        return (*values, targets, latent, active)


C2_METRICS = ("loss", "dino_global", "dino_residual")
METRICS = (
    "loss",
    "semantic",
    "appearance",
    "dino",
    "accuracy",
    "dino_global",
    "dino_residual",
    "flow",
)


def _loss(model, flow, data, pairs, args, amp, validation_rng=None):
    query, sid, exclude, dino, targets, latent, active = data.batch(
        pairs, validation=validation_rng is not None
    )
    with torch.autocast(
        device_type=torch.device(args.device).type, dtype=torch.bfloat16, enabled=amp
    ):
        out = model(query, sid, exclude)
    global_loss, residual_loss = branch_losses(out["tokens"], dino)
    dino_loss = args.global_weight * global_loss + args.residual_weight * residual_loss
    if args.variant == "c2":
        return torch.stack((args.dino_weight * dino_loss, global_loss, residual_loss), dim=1)

    labels, app, valid = targets
    logits = args.logit_scale * (out["semantic"].float() @ data.prototypes.T)
    sem = F.cross_entropy(logits, labels, reduction="none")
    appearance = (1.0 - (out["appearance"].float() * app).sum(1)) * valid.float()
    total = args.sem_weight * sem + args.app_weight * appearance + args.dino_weight * dino_loss
    velocity = torch.zeros_like(sem)
    if flow is not None and len(latent):
        cond = out["tokens"] if active is None else out["tokens"].index_select(0, active)
        available = flow_loss(flow, latent, cond, args, generator=validation_rng)
        velocity = available if active is None else velocity.index_copy(0, active, available)
        total = total + args.flow_weight * velocity
    correct = (logits.argmax(1) == labels).float()
    return torch.stack(
        (total, sem, appearance, dino_loss, correct, global_loss, residual_loss, velocity), dim=1
    )


@torch.no_grad()
def _validate(model, flow, data, args, amp):
    model.eval()
    if flow is not None:
        flow.eval()
    scores = []
    for sid in range(len(args.subs)):
        # Match v11 validation: same UID, time and noise for every subject.
        generator = torch.Generator().manual_seed(123)
        pairs = [(sid, o) for o in range(len(data.val))]
        for i in range(0, len(pairs), args.bs):
            scores.append(_loss(model, flow, data, pairs[i : i + args.bs], args, amp, generator))
    model.train()
    if flow is not None:
        flow.train()
    per_subject = torch.cat(scores).reshape(len(args.subs), len(data.val), -1).mean(1).cpu()
    values = per_subject.mean(0).tolist()
    if not all(map(isfinite, values)):
        raise ValueError("Non-finite validation score")
    return values, per_subject[:, 0].tolist()


def _restore(root, args, model, flow, opt, sampler, cuda):
    path = root / "state_latest.pt"
    if not path.exists():
        if any(root.glob("decoder_*.pt")):
            raise FileExistsError(f"Missing {path}. Choose a fresh --out.")
        if (root / "train_log.csv").exists():
            if not args.resume:
                raise FileExistsError(
                    "Previous run stopped before its first checkpoint. Use --resume to restart."
                )
            log_line(
                "[V4] 첫 체크포인트 저장 전 중단되었습니다. 같은 설정으로 첫 스텝부터 시작합니다."
            )
        return 0, [0] * len(args.subs), 0.0, []
    if not args.resume:
        raise FileExistsError(f"Use --resume or choose a new --out. Found {path}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["variant"] != args.variant or ck["manifest"] != fingerprint([root / "manifest.json"]):
        raise ValueError("Resume configuration differs from the saved run.")
    step = ck["step"]
    if step > args.steps:
        raise ValueError(f"Already at step {step}. Use v4-predict for an earlier checkpoint.")
    model.load_state_dict(ck["model"], strict=True)
    if flow is not None:
        load_adapter_state(flow, ck["lora"])
    opt.load_state_dict(ck["optimizer"])
    sampler.load_state_dict(ck["sampler"])
    if sampler.drawn != step * args.bs * args.accum or sum(ck["counts"]) != sampler.drawn:
        raise ValueError("Inconsistent subject sampling state")
    torch.set_rng_state(ck["rng"])
    if cuda and ck["cuda_rng"] is not None:
        torch.cuda.set_rng_state(ck["cuda_rng"], device=args.device)
    log_line(f"[V4] 상태 복원 | step {step} | {ck['counts']}")
    return step, ck["counts"], ck["elapsed"], ck["history"]


def _store_csv(root, history):
    tmp = root / ".train_log.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    tmp.replace(root / "train_log.csv")


def _flow_settings(args):
    if args.variant != "cd":
        return None
    return dict(
        model=str(args.model),
        rank=args.rank,
        alpha=args.alpha,
        lr=args.flow_lr,
        weight=args.flow_weight,
        tok_noise=args.tok_noise,
        p_uncond=args.p_uncond,
        grad_ckpt=args.grad_ckpt,
    )


def _bundle(info, step, model, flow):
    return dict(
        info,
        step=step,
        model=model.state_dict(),
        lora=adapter_state(flow) if flow is not None else None,
    )


def train(args):
    from train.pipeline import validate_training

    validate_training(args)
    metrics = C2_METRICS if args.variant == "c2" else METRICS
    cuda = torch.device(args.device).type == "cuda"
    if cuda:
        torch.cuda.set_device(torch.device(args.device).index or 0)
    amp = bool(cuda and args.bf16 and torch.cuda.is_bf16_supported())
    torch.manual_seed(args.seed)
    root = args.out / args.variant
    bank, digest = load_bank(args)
    data = _Targets(args, bank, digest)
    net = dict(
        width=args.decoder_width,
        adapter_dim=args.adapter_dim,
        clip_dim=None if data.clip_path is None else data.text.shape[1],
        n_subjects=len(bank["subjects"]),
    )
    settings = dict(
        format="roi-prism-cd-v1",
        variant=args.variant,
        flow=_flow_settings(args),
        weight_decay=0.0,
        bank=digest,
        subjects=args.subs,
        network=net,
        seed=args.seed,
        bs=args.bs,
        accum=args.accum,
        hold=args.hold,
        lr=args.decoder_lr,
        bf16=amp,
        dino_weight=args.dino_weight,
        global_weight=args.global_weight,
        residual_weight=args.residual_weight,
        dino=fingerprint(data.paths),
        val_queries=data.val_hash,
    )
    if data.clip_path is not None:
        # Preserve the complete v13 manifest for existing C and C+D runs.
        settings.update(
            zgt=data.zgt_hash,
            skipped_flow_uids=data.skipped,
            logit_scale=args.logit_scale,
            sem_weight=args.sem_weight,
            app_weight=args.app_weight,
            clip=fingerprint([data.clip_path]),
        )
    record_run(root, settings)
    write_report(root / "val_uids.json", data.val)
    model = ROITokenDecoder(bank["bank_h"], bank["bank_ok"], **net).to(args.device)
    groups = [{"params": list(model.parameters()), "lr": args.decoder_lr}]
    flow = build_flow(args) if args.variant == "cd" else None
    if flow is not None:
        lora = [p for p in flow.parameters() if p.requires_grad]
        if not lora:
            raise ValueError("No trainable LoRA parameters in D")
        groups.append({"params": lora, "lr": args.flow_lr})
    trainable = [p for group in groups for p in group["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=settings["weight_decay"])
    sampler = BalancedSampler(len(args.subs), len(data.train), args.seed)
    start, counts, elapsed, history = _restore(root, args, model, flow, opt, sampler, cuda)
    if history:
        _store_csv(root, history)
    info = {
        key: settings[key] for key in ("format", "variant", "flow", "bank", "subjects", "network")
    }
    if data.clip_path is not None:
        info.update(text=data.text, classes=data.classes)
    latest = root / "state_latest.pt"
    if start and not (root / f"decoder_{start}.pt").exists():
        save_torch(
            _bundle(info, start, model, flow),
            root / f"decoder_{start}.pt",
        )
    log_line(
        f"[V4] {args.variant.upper()} | {args.device} | bf16={amp} | {sum(p.numel() for p in trainable):,} trainable parameters | "
        f"{len(data.train)} train, {len(data.val)} val | {args.bs} × {args.accum} | {args.subs}"
    )
    timer = perf_counter()
    tlog, last = timer, start
    batches, subjects = [], []
    for step in range(start + 1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            pairs = sampler.draw(args.bs)
            for s, _ in pairs:
                counts[s] += 1
                subjects.append(s)
            values = _loss(model, flow, data, pairs, args, amp)
            (values[:, 0].mean() / args.accum).backward()
            batches.append(values.detach())
        # Match shared V4: one norm bound per optimizer group.
        for group in opt.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], 1.0, error_if_nonfinite=True)
        opt.step()
        save = step == args.steps or (args.save_every and step % args.save_every == 0)
        val = bool(
            data.val and args.val_every and (step % args.val_every == 0 or step == args.steps)
        )
        if step == 1 or save or val or step % args.log_every == 0:
            measures = torch.cat(batches).cpu()
            now = perf_counter()
            per_step = (now - tlog) / (step - last)
            validation, val_sub = (
                _validate(model, flow, data, args, amp)
                if val
                else ([None] * len(metrics), [None] * len(args.subs))
            )
            row = dict(
                step=step,
                **dict(zip(metrics, measures.mean(0).tolist())),
                **{"val_" + k: v for k, v in zip(metrics, validation)},
                sec_per_step=per_step,
                elapsed_sec=elapsed + perf_counter() - timer,
                peak_gpu_mib=torch.cuda.max_memory_allocated(args.device) / 2**20 if cuda else 0.0,
            )
            for sid, sub in enumerate(args.subs):
                sample = measures[torch.tensor(subjects) == sid, 0]
                row["seen_" + sub] = counts[sid]
                row["val_loss_" + sub] = val_sub[sid]
                row["loss_" + sub] = sample.mean().item() if len(sample) else None
            batches.clear()
            subjects.clear()
            history.append(row)
            terms = f"global {row['dino_global']:.4f} | residual {row['dino_residual']:.4f}"
            if data.clip_path is not None:
                terms = f"sem {row['semantic']:.4f} | app {row['appearance']:.4f} | {terms} | flow {row['flow']:.4f}"
            log_line(
                f"[V4] {step}/{args.steps} | loss {row['loss']:.5f} | {terms} | "
                f"seen {counts} | {per_step:.3f}s/step"
                + (f" | val {validation[0]:.4f}" if val else "")
            )
            if save:
                payload = _bundle(info, step, model, flow)
                save_torch(
                    dict(
                        payload,
                        manifest=fingerprint([root / "manifest.json"]),
                        optimizer=opt.state_dict(),
                        sampler=sampler.state_dict(),
                        counts=counts,
                        history=history,
                        elapsed=row["elapsed_sec"],
                        rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(args.device) if cuda else None,
                    ),
                    latest,
                )
                dest = root / f"decoder_{step}.pt"
                save_torch(payload, dest)
                log_line(f"[V4] 저장 | {dest} | {latest.name}")
            _store_csv(root, history)
            tlog, last = perf_counter(), step
    return root / f"decoder_{args.steps}.pt"
