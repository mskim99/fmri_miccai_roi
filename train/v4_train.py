"""Shared V14 trainer with optional CLIP heads, flow or standalone V14-3 schedule."""

from __future__ import annotations

import csv
import hashlib
from math import isfinite
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from preprocess import SYN, _exclude_test, read_keys
from train.flow import adapter_state, build_flow, flow_loss, load_adapter_state
from train.g33_bank import load_bank, load_queries
from train.g33_feat import TOKEN_SHAPE, read_dino, split_for_v4
from train.run_io import (
    DECODER_FORMAT,
    check_decoder_run,
    fingerprint,
    log_line,
    read_json,
    record_run,
    save_torch,
    write_report,
)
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
        self.text = None
        self.labels = None
        self.text_only = args.variant == "v144b"
        if self.text_only:
            # Align category IDs to sorted train + holdout UIDs, not the Bank column order.
            by_uid = {uid: syn for syn, uid in (key.split("/") for key in keys)}
            unknown = set(by_uid.values()).difference(SYN)
            if unknown:
                raise ValueError(f"Unknown V14-4B training category {min(unknown)}")
            self.classes = SYN
            self.labels = torch.tensor(
                [SYN.index(by_uid[uid]) for uid in train + val], dtype=torch.long
            )
        elif args.variant != "c2":
            from train.clip_targets import load_clip

            self.clip_path = args.out / "clip/targets.pt"
            clip = load_clip(self.clip_path, train, val)
            if args.variant == "v143":
                from train.clip_targets import verify_teacher

                verify_teacher(args, clip["meta"])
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
        if args.variant != "v143":
            self.cache_targets(args)

    def cache_targets(self, args):
        if args.cache_dino and self.cached is None:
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
        return torch.from_numpy(read_dino(self.paths[index]))

    def queries(self, si, oi, validation):
        subject = self.peers[si]
        if validation:
            query = self.holdout[si, oi]
            excluded = torch.full_like(si, -1)
        else:
            excluded = self.columns[oi]
            query = self.bank[subject, excluded]
        return tuple(t.to(self.device, non_blocking=True) for t in (query, subject, excluded))

    def dino_batch(self, oi):
        tokens = (
            self.cached.index_select(0, oi.to(self.cached.device))
            if self.cached is not None
            else torch.stack([self._read(i) for i in oi.tolist()])
        )
        return tokens.to(self.device, non_blocking=True)

    def clip_batch(self, oi):
        if self.text_only:
            return self.labels[oi].to(self.device, non_blocking=True), None, None
        return tuple(
            t[oi].to(self.device, non_blocking=True) for t in (self.labels, self.app, self.valid)
        )

    def batch(self, pairs, validation=False):
        si, oi = torch.tensor(pairs, dtype=torch.long).unbind(1)
        inputs = self.queries(si, oi, validation)
        if validation:
            oi = oi + len(self.train)
        values = (*inputs, self.dino_batch(oi))
        targets = self.clip_batch(oi) if self.labels is not None else None
        latent, active = None, None
        if self.zgt is not None:
            if self.flow_mask is not None:
                valid_idx = self.flow_mask[oi].nonzero(as_tuple=True)[0]
                oi = oi[valid_idx]
                active = valid_idx.to(self.device)
            latent = self.zgt[oi].to(self.device, non_blocking=True)
        return (*values, targets, latent, active)


C2_METRICS = ("loss", "dino_global", "dino_residual")
V144B_METRICS = ("loss", "semantic", "accuracy", "dino", "dino_global", "dino_residual")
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
    if args.variant == "v143":
        from train.v143_schedule import phase_loss

        return phase_loss(model, data, pairs, args, amp, validation_rng is not None)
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
    correct = (logits.argmax(1) == labels).float()
    if args.variant == "v144b":
        total = args.sem_weight * sem + args.dino_weight * dino_loss
        return torch.stack((total, sem, correct, dino_loss, global_loss, residual_loss), dim=1)
    appearance = (1.0 - (out["appearance"].float() * app).sum(1)) * valid.float()
    total = args.sem_weight * sem + args.app_weight * appearance + args.dino_weight * dino_loss
    velocity = torch.zeros_like(sem)
    if flow is not None and len(latent):
        cond = out["tokens"] if active is None else out["tokens"].index_select(0, active)
        available = flow_loss(flow, latent, cond, args, generator=validation_rng)
        velocity = available if active is None else velocity.index_copy(0, active, available)
        total = total + args.flow_weight * velocity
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


_BUNDLE_KEYS = ("format", "variant", "flow", "bank", "subjects", "network")


def _restore(root, args, model, flow, opt, sampler, cuda, ck=None):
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
    if ck is None:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or ck.get("format") != DECODER_FORMAT:
        raise ValueError(f"Cannot resume a pre-V14 state at {path}. Choose a fresh --out.")
    manifest = root / "manifest.json"
    settings = read_json(manifest)
    if ck.get("manifest") != fingerprint([manifest]) or any(
        ck.get(key) != settings[key] for key in _BUNDLE_KEYS
    ):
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


def _semantic_init(args, root, data):
    """Keep the 13 frozen prototypes and trainable text tail self-contained on resume."""
    from train.clip_block import load_text
    from train.v144b import validate_network

    path = root / "state_latest.pt"
    tail = state = None
    if path.is_file():
        if not args.resume:
            raise FileExistsError(f"Use --resume to continue {root}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (
            not isinstance(state, dict)
            or state.get("format") != DECODER_FORMAT
            or state.get("variant") != "v144b"
            or state.get("classes") != SYN
        ):
            raise ValueError(f"Expected a V14-4B state at {path}")
        validate_network(state.get("network"))
        spec = state["network"]["clip_spec"]
        if args.clip_rank != spec["rank"]:
            raise ValueError("Cannot change CLIP LoRA rank on resume")
        text = state.get("text")
        log_line("[V14-4B] 자체 체크포인트의 Text Block과 범주 벡터 복원")
    else:
        log_line(f"[V14-4B] {args.clip_model} | 텍스트 블록과 {len(SYN)}개 범주 초기화 | CPU")
        spec, tail, text = load_text(args.clip_model, args.clip_pretrained, args.clip_rank)
    if (
        not isinstance(text, torch.Tensor)
        or text.shape != (len(SYN), spec["out_dim"])
        or not torch.allclose(text.float().norm(dim=1), torch.ones(len(SYN)), atol=1e-4)
    ):
        raise ValueError("Invalid V14-4B text prototypes")
    data.text = text.detach().float().cpu().contiguous()
    data.prototypes = data.text.to(args.device)
    return spec, tail, state


def train(args):
    from train.pipeline import validate_training

    validate_training(args)
    root = args.out / args.variant
    check_decoder_run(root)
    staged = args.variant == "v143"
    semantic_only = args.variant == "v144b"
    metrics = C2_METRICS if args.variant == "c2" else METRICS
    if semantic_only:
        metrics = V144B_METRICS
    if staged:
        from train import v143_schedule as schedule
        from train.v143 import phase_at

        metrics = schedule.METRICS
    cuda = torch.device(args.device).type == "cuda"
    if cuda:
        torch.cuda.set_device(torch.device(args.device).index or 0)
    amp = bool(cuda and args.bf16 and torch.cuda.is_bf16_supported())
    torch.manual_seed(args.seed)
    bank, digest = load_bank(args)
    data = _Targets(args, bank, digest)
    resume_state = None
    if semantic_only:
        from train.v144b import SemanticDecoder

        spec, tail, resume_state = _semantic_init(args, root, data)
    net = dict(
        width=args.decoder_width,
        adapter_dim=args.adapter_dim,
        clip_dim=None if data.text is None else data.text.shape[1],
        n_subjects=len(bank["subjects"]),
    )
    settings = dict(
        format=DECODER_FORMAT,
        variant=args.variant,
        flow=_flow_settings(args),
        weight_decay=0.0,
        bank=digest,
        subjects=list(args.subs),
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
    source = getattr(args, "reuse_g33", None)
    if source and (source / args.variant / "manifest.json").is_file():
        previous = read_json(source / args.variant / "manifest.json")
        if previous.get("dino") and previous["dino"] != settings["dino"]:
            raise ValueError("DINO targets differ from the source run. Verify --dino and --hold.")
    if data.clip_path is not None:
        settings.update(
            zgt=data.zgt_hash,
            skipped_flow_uids=data.skipped,
            logit_scale=args.logit_scale,
            sem_weight=args.sem_weight,
            app_weight=args.app_weight,
            clip=fingerprint([data.clip_path]),
        )
    if semantic_only:
        net["clip_spec"] = spec
        settings.update(
            clip_model=args.clip_model,
            clip_pretrained=str(args.clip_pretrained),
            text_sha256=hashlib.sha256(data.text.numpy()).hexdigest(),
            labels_sha256=hashlib.sha256(data.labels.numpy()).hexdigest(),
            sem_weight=args.sem_weight,
            logit_scale=args.logit_scale,
        )
    if staged:
        model = schedule.create_model(args, root, net, bank, settings)
    record_run(root, settings)
    write_report(root / "val_uids.json", data.val)
    if semantic_only:
        model = SemanticDecoder(bank["bank_h"], bank["bank_ok"], tail=tail, **net)
    elif not staged:
        model = ROITokenDecoder(bank["bank_h"], bank["bank_ok"], **net)
    model = model.to(args.device)
    params = (
        model.optim_parameters() if staged else [p for p in model.parameters() if p.requires_grad]
    )
    groups = [{"params": params, "lr": args.decoder_lr}]
    flow = build_flow(args) if args.variant == "cd" else None
    if flow is not None:
        lora = [p for p in flow.parameters() if p.requires_grad]
        if not lora:
            raise ValueError("No trainable LoRA parameters in D")
        groups.append({"params": lora, "lr": args.flow_lr})
    trainable = [p for group in groups for p in group["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=settings["weight_decay"])
    sampler = BalancedSampler(len(args.subs), len(data.train), args.seed)
    start, counts, elapsed, history = _restore(
        root, args, model, flow, opt, sampler, cuda, ck=resume_state
    )
    del resume_state
    if history:
        _store_csv(root, history)
    info = {key: settings[key] for key in _BUNDLE_KEYS}
    if data.text is not None:
        info.update(text=data.text, classes=data.classes)
    latest = root / "state_latest.pt"
    if start and not (root / f"decoder_{start}.pt").exists():
        save_torch(
            _bundle(info, start, model, flow),
            root / f"decoder_{start}.pt",
        )
    log_line(
        f"[V4] {args.variant.upper()} | V14 | width={args.decoder_width} | {args.device} | bf16={amp} | {sum(p.numel() for p in trainable):,} optimizer parameters | "
        f"{len(data.train)} train, {len(data.val)} val | {args.bs} × {args.accum} | {args.subs}"
    )
    timer = perf_counter()
    tlog, last = timer, start
    batches, subjects = [], []
    for step in range(start + 1, args.steps + 1):
        active_metrics = metrics
        boundary = False
        phase = "joint" if semantic_only else None
        if staged:
            phase = phase_at(step, net)
            if phase != model.phase:
                schedule.enter_phase(args, data, model, phase, amp)
            active_metrics = schedule.ACTIVE[phase]
            boundary = phase != phase_at(step + 1, net)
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
        save = boundary or step == args.steps or (args.save_every and step % args.save_every == 0)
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
                else ([None] * len(active_metrics), [None] * len(args.subs))
            )
            train_values = dict(zip(active_metrics, measures.mean(0).tolist()))
            val_values = dict(zip(active_metrics, validation))
            row = dict(
                step=step,
                **({"phase": phase} if phase else {}),
                **{k: train_values.get(k) for k in metrics},
                **{"val_" + k: val_values.get(k) for k in metrics},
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
            terms = []
            if phase:
                terms.append(phase)
            if semantic_only:
                terms.append(f"acc {row['accuracy']:.2%}")
            for key, short in (
                ("semantic", "sem"),
                ("appearance", "app"),
                ("dino_global", "global"),
                ("dino_residual", "residual"),
                ("flow", "flow"),
            ):
                if row.get(key) is not None:
                    terms.append(f"{short} {row[key]:.4f}")
            terms = " | ".join(terms)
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
