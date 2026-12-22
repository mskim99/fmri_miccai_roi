"""Cold start, phase-local objectives and in-memory frozen features for V14-3."""

import torch
from torch.nn import functional as F

from train.run_io import log_line, read_json
from train.v4_decoder import branch_losses
from train.v143 import IndependentDecoder

METRICS = ("loss", "semantic", "appearance", "accuracy", "dino", "dino_global", "dino_residual")
ACTIVE = {
    "branch": METRICS[:4],
    "geometry": ("loss", *METRICS[4:]),
    "joint": METRICS,
}


def create_model(args, root, net, bank, settings):
    """Only on first initialization fetch the original pretrained OpenCLIP weights."""
    from train.clip_block import load_pair

    tails = None
    if (root / "state_latest.pt").exists():
        if not args.resume:
            raise FileExistsError(f"Use --resume to continue {root}")
        previous = read_json(root / "manifest.json")
        spec = previous["network"]["clip_spec"]
        if any(cfg["rank"] != args.clip_rank for cfg in spec.values()):
            raise ValueError("Cannot change CLIP LoRA rank on resume")
        log_line("[V14-3] 복원할 CLIP 블록은 V14-3 체크포인트에 포함되어 있습니다.")
    else:
        log_line(f"[V14-3] 독립 초기화 | OpenCLIP {args.clip_model} | CPU")
        spec, text, vision = load_pair(args.clip_model, args.clip_pretrained, args.clip_rank)
        tails = (text, vision)

    net.update(
        clip_spec=spec,
        decoder_rank=args.decoder_rank,
        branch_steps=args.branch_steps,
        geometry_steps=args.geometry_steps,
    )
    settings.update(clip_model=args.clip_model, clip_pretrained=str(args.clip_pretrained))
    return IndependentDecoder(bank["bank_h"], bank["bank_ok"], tails=tails, **net)


@torch.no_grad()
def _cache_train_memory(args, data, model, amp):
    """Rebuild after a restore. Only frozen training rows are cached, never validation/test."""
    total = len(args.subs) * len(data.train)
    log_line(f"[V14-3] 학습용 ROI 및 CLIP 토큰 캐싱 | {total} rows")
    # Flat subject-major indexing is independent of the shuffled object sequence.
    storage = None
    # No gradients or DINO patches are needed, so more rows fit in this GPU pass.
    batch_size = max(32, args.bs) if torch.device(args.device).type == "cuda" else args.bs
    for i in range(0, total, batch_size):
        pairs = [divmod(k, len(data.train)) for k in range(i, min(i + batch_size, total))]
        si, oi = torch.as_tensor(pairs, dtype=torch.long).unbind(1)
        query, sid, exclude = data.queries(si, oi, validation=False)
        with torch.autocast(
            device_type=torch.device(args.device).type, dtype=torch.bfloat16, enabled=amp
        ):
            encoded = model.encode(query, sid, exclude)
        parts = encoded["roi"], encoded["factors"]
        if storage is None:
            storage = tuple(x.new_empty((total, *x.shape[1:])) for x in parts)
        for buf, part in zip(storage, parts):
            buf[i : i + len(pairs)].copy_(part)
    if storage is None or not all(torch.isfinite(buf).all() for buf in storage):
        raise ValueError("Invalid V14-3 memory cache")
    log_line(f"[V14-3] 학습용 토큰 캐싱 완료 | {total} rows")
    return storage


def enter_phase(args, data, model, phase, amp):
    model.set_phase(phase)
    data.frozen = None
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log_line(f"[V14-3] {phase} | {count:,} trainable parameters")
    if phase != "branch":
        data.cache_targets(args)
    if phase == "geometry":
        data.frozen = _cache_train_memory(args, data, model, amp)


def phase_loss(model, data, pairs, args, amp, validation):
    phase = model.phase
    si, oi = torch.tensor(pairs, dtype=torch.long).unbind(1)
    with torch.autocast(
        device_type=torch.device(args.device).type, dtype=torch.bfloat16, enabled=amp
    ):
        if phase == "geometry" and not validation:
            indices = (si * len(data.train) + oi).to(data.device)
            out = model.decode(*(buf.index_select(0, indices) for buf in data.frozen))
        else:
            out = model(*data.queries(si, oi, validation))
    if validation:
        oi = oi + len(data.train)
    terms = {}
    if phase != "geometry":
        labels, appearance, valid = data.clip_batch(oi)
        logits = args.logit_scale * (out["semantic"].float() @ data.prototypes.T)
        sem = F.cross_entropy(logits, labels, reduction="none")
        app = (1.0 - (out["appearance"].float() * appearance).sum(1)) * valid.float()
        terms.update(semantic=sem, appearance=app, accuracy=(logits.argmax(1) == labels).float())
        terms["loss"] = args.sem_weight * sem + args.app_weight * app
    if phase != "branch":
        global_loss, residual = branch_losses(out["tokens"], data.dino_batch(oi))
        dino = args.global_weight * global_loss + args.residual_weight * residual
        terms.update(dino=dino, dino_global=global_loss, dino_residual=residual)
        terms["loss"] = terms.get("loss", 0) + args.dino_weight * dino
    return torch.stack([terms[key] for key in ACTIVE[phase]], dim=1)
