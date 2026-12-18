"""Shared I/O for train_s3 and train_a19, plus the independent A11 entry point.

run_training dispatches after prism.py resolves the YAML. The stage modules own
the model selection, objective, Bank lifecycle, update loop and save schedule.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import shutil
import time
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from train.run_io import log_line as _log, save_torch
from train.model import (
    Prism as Prism,  # v5 import compatibility
    autocast,
    check_load,
    encoder_paths,
    inject_lora,
    load_encoders,
    merged_lora_weights,
)
from preprocess import (
    CLASSES,
    FRAMES,
    SYN,
    category_prompt,
    load_fmri,
    load_slat,
    read_keys,
    slat_splits,
)

# region Training samples and balanced batches


def _duration(seconds):
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def targets(path, field):
    with np.load(path) as z:
        values, valid = z[field].astype(np.float32), z["ok"]
        return {
            str(key).split("/")[-1]: (values[i], bool(valid[i])) for i, key in enumerate(z["keys"])
        }


class ShapeSet(Dataset):
    def __init__(self, args, split, subjects, app, brightness, *, log=_log):
        self.split = split
        self.root, self.tgt = args.data_root, args.tgt
        self.subjects, self.app, self.brightness = subjects, app, brightness
        log(f"[DATA] {split} 목록 읽는 중 | {self.root}")
        self.keys = read_keys(self.root, split)
        count = len(self.keys)
        log(f"[DATA] {split} DINO 파일 검사 시작 | {count}개 | {self.tgt / 'dino'}")
        for i, k in enumerate(self.keys, 1):
            syn, uid = k.split("/")
            if syn not in CLASSES:
                raise ValueError(f"Unknown training/evaluation category {syn}")
            if not (self.tgt / "dino" / f"{uid}.npy").is_file():
                raise FileNotFoundError(
                    f"Missing DINO target for {k}. Run python prism.py dino first."
                )
            if i % 250 == 0 or i == count:
                log(f"[DATA] {split} DINO 검사 | {i}/{count}")
        if split == "train":
            for field, table in (("appearance", app), ("brightness", brightness)):
                if table is not None and not any(
                    table.get(key.split("/")[1], (None, False))[1] for key in self.keys
                ):
                    raise ValueError(f"No valid {field} targets match training UIDs")
        self.items = []
        for si, sub in enumerate(subjects):
            before = len(self.items)
            log(f"[DATA] {split} fMRI 검사 시작 | {sub} ({si + 1}/{len(subjects)})")
            for j, k in enumerate(self.keys):
                if (self.root / sub / "npy_data" / f"{k}.npy").is_file():
                    self.items.append((si, j))
                if (j + 1) % 250 == 0 or j + 1 == count:
                    log(f"[DATA] {sub} | 검사 {j + 1}/{count} | 사용 가능 {len(self.items) - before}")
        if len({si for si, _ in self.items}) != len(subjects):
            raise ValueError(f"An entire subject is missing fMRI data in {split}")
        if split == "train" and len({j for _, j in self.items}) != len(self.keys):
            raise ValueError("Every reference object needs fMRI data from at least one subject")
        log(f"[DATA] {split} | {len(self.keys)} objects, {len(self.items)} fMRI samples")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        si, obj = self.items[index]
        key = self.keys[obj]
        syn, uid = key.split("/")
        app, ok = self.app.get(uid, (np.zeros(2, np.float32), False))
        row = {
            "fmri": load_fmri(self.root, self.subjects[si], key),
            "frame_idx": torch.tensor(FRAMES),
            "cls": SYN.index(syn),
            "subj": si,
            "obj": obj,
            "cond_tokens": torch.from_numpy(np.load(self.tgt / "dino" / f"{uid}.npy")),
            "app": app,
            "app_ok": ok,
        }
        if self.brightness is not None:
            row["bri"], row["bri_ok"] = self.brightness.get(uid, (np.float32(0), False))
        return row


class BalancedBatches(Sampler):
    """Shuffle each subject's examples independently and draw equally from each subject."""

    def __init__(self, items, bs):
        self.by = {}
        for i, (si, _) in enumerate(items):
            self.by.setdefault(si, []).append(i)
        self.per = bs // len(self.by)
        self.n = min(map(len, self.by.values())) // self.per
        if not self.n:
            raise ValueError("Not enough fMRI samples per subject for this batch size")

    def __len__(self):
        return self.n

    def __iter__(self):
        perm = [np.random.permutation(v) for v in self.by.values()]
        for i in range(0, self.n * self.per, self.per):
            yield [int(j) for v in perm for j in v[i : i + self.per]]


# endregion


# region Stage initialization, prototypes and reference bank


def load_stage(model, checkpoint, stage, subjects, keys, resume):
    if list(checkpoint["subs"]) != subjects or list(checkpoint["classes"]) != SYN:
        raise ValueError("Subject or category order differs from the checkpoint")
    if checkpoint.get("references", keys) != keys:
        raise ValueError(
            "Training objects or their order changed since this checkpoint was created"
        )
    state = checkpoint["model"]
    roi = getattr(model, "match_in", None) == "roi"
    if roi != (checkpoint.get("args", {}).get("arch") == "roi_v1"):
        raise ValueError("ROI and original PRISM checkpoints cannot be interchanged. Start ROI s3.")
    if roi:
        from train.roi_masks import ROI_NAMES
        expected = stage if resume else "s3"
        if checkpoint["args"].get("stage") != expected:
            raise ValueError(f"Expected an ROI {expected} checkpoint")
        if tuple(checkpoint.get("roi_names", ())) != ROI_NAMES or checkpoint.get("references") != keys:
            raise ValueError("ROI order or reference keys changed")
        if not torch.equal(model.roi_masks.cpu(), state["roi_masks"].cpu()):
            raise ValueError("ROI masks changed. Restart s3 or use the original masks.")
        check_load(model, state, ("bri.",) if stage == "a19" and not resume else ())
        return
    if resume:
        check_load(model, state)
    elif stage == "a19":
        # The non-ROI brightness model also adds semantic matching parameters.
        if "bri.weight" in state or "match_h" in state:
            raise ValueError("Initialize a19 from an s3 checkpoint")
        check_load(model, state, ("match_", "sm_", "bank_t", "bri."))
        torch.nn.init.zeros_(model.film.weight)
        torch.nn.init.zeros_(model.film.bias)


@torch.no_grad()
def build_prototypes(device, *, log=_log):
    import open_clip

    log("[CLIP] ViT-H-14 가중치 로딩 중 | laion2b_s32b_b79k | 캐시가 없으면 다운로드")
    model, _, _ = open_clip.create_model_and_transforms("ViT-H-14", pretrained="laion2b_s32b_b79k")
    log(f"[CLIP] 토크나이저 준비 및 범주 {len(SYN)}개 인코딩 중 | {device}")
    tok = open_clip.get_tokenizer("ViT-H-14")
    model = model.to(device).eval()
    tokens = tok([f"a 3D object of {CLASSES[s]}" for s in SYN]).to(device)
    return torch.nn.functional.normalize(model.encode_text(tokens).float(), dim=-1)


@torch.no_grad()
def initialize_bank(model, dataset, args, *, log=_log, final=False):
    """Fill references directly from all observed training pairs, never the sampler.

    final=True uses the last optimizer update in eval mode. Preserve fitted
    normalization and replace every EMA entry (including invalid slots).
    """
    if getattr(dataset, "split", "train") != "train":
        raise ValueError("The Bank can only use the training split.")
    if final and args.stage != "s3":
        raise ValueError("Only S-3 can finalize the Bank.")
    device = args.device
    if final:
        log("[BANK-FINAL] S-3 최종 가중치로 훈련 Bank 재구성 시작 | eval | no_grad")
        model.eval()
    else:
        model.train()
    interval = getattr(args, "bank_log_every", 1)
    batch_size = 16
    ids_by_subject = [[] for _ in dataset.subjects]
    for si, idx in dataset.items:
        ids_by_subject[si].append(idx)
    offsets = [0]
    for ids in ids_by_subject:
        offsets.append(offsets[-1] + len(ids))
    total = offsets[-1]

    # A pass counts available (subject, object) pairs, including partial batches.
    # A generator resumes after its caller has actually processed the batch.
    def batches(si, phase="BANK"):
        nonlocal started
        ids = ids_by_subject[si]
        n, sub = len(ids), dataset.subjects[si]
        nb = math.ceil(n / batch_size)
        if si == 0:
            started = time.monotonic()
            log(f"[{phase}] 시작 | 피험자 {len(dataset.subjects)}명 | 전체 {total}개 | "
                f"배치 크기 {batch_size} | 출력 간격 {interval}배치")
        log(f"[{phase}] {sub} ({si + 1}/{len(dataset.subjects)}) | 0/{n} | 첫 배치 읽는 중")
        for i in range(0, n, batch_size):
            indices = ids[i : i + batch_size]
            batch = i // batch_size + 1
            x = torch.stack(
                [load_fmri(dataset.root, dataset.subjects[si], dataset.keys[j]) for j in indices]
            ).to(device)
            subjects = torch.full((len(x),), si, dtype=torch.long, device=device)
            frames = torch.tensor(FRAMES, device=device).expand(len(x), -1)
            if batch == 1:
                log(f"[{phase}] {sub} | 첫 배치 로딩 완료 | {len(indices)}개 인코딩 중")
            yield indices, (x, frames, subjects)
            if batch != 1 and batch != nb and batch % interval:
                continue
            if torch.device(device).type == "cuda":
                torch.cuda.current_stream(device).synchronize()
            done = i + len(indices)
            overall = offsets[si] + done
            elapsed = max(time.monotonic() - started, 1e-6)
            rate = overall / elapsed
            eta = (total - overall) / rate
            log(f"[{phase}] {sub} | 배치 {batch}/{nb} | {done}/{n} ({done/n:.1%}) | "
                f"전체 {overall}/{total} ({overall/total:.1%}) | {rate:.2f}개/초 | "
                f"경과 {_duration(elapsed)} | 남은 시간 {_duration(eta)}")

    started = time.monotonic()

    roi = model.match_in == "roi"
    phase = "BANK-FINAL" if final else "BANK"
    if roi and args.stage == "a19":
        if model.bank_ok.all(0).sum() < 2:
            raise ValueError("ROI matching needs at least two shared training UIDs")
        log("[BANK] A-19 | S-3의 고정 Bank 재사용 | 재계산 생략")
        return

    if roi:
        if not final:
            log("[ROI] S-3 훈련 Bank 구성 중")
        model.eval()
    elif not model.finetuning and not final:
        for si in range(len(dataset.subjects)):
            n = 0
            s1 = torch.zeros_like(model.feat_mu[si], dtype=torch.float64)
            s2 = torch.zeros_like(s1)
            for _, (x, _, subjects) in batches(si, "FEAT-NORM"):
                with autocast(device):
                    t = model.encode_frames(x, subjects).float().flatten(0, 1).double()
                s1 += t.sum(0)
                s2 += (t * t).sum(0)
                n += len(t)
            mu = s1 / n
            model.feat_mu[si] = mu.float()
            model.feat_sd[si] = ((s2 / n - mu * mu).clamp_min(0).sqrt() + 1e-6).float()

    if model.match_in == "sem":
        for si in range(len(dataset.subjects)):
            with autocast(device):
                rows = torch.cat(
                    [model(*inputs, bank_init=True)["sv_raw"].float()
                     for _, inputs in batches(si, "SEM-NORM")]
                )
            if len(rows) < 2:
                raise ValueError("Semantic matching requires two training samples per subject")
            model.sm_mu[si] = rows.mean(0)
            model.sm_sd[si] = rows.std(0) + 1e-6

    if roi or final:
        model.bank_h.zero_()
        model.bank_ok.zero_()
    for si, sub in enumerate(dataset.subjects):
        for ids, inputs in batches(si, phase):
            with autocast(device):
                out = model(*inputs, bank_init=True)
            query = out["bank_cur"].float()
            if final and not torch.isfinite(query).all():
                raise ValueError(f"Non-finite Bank features for {sub} at reference {ids[0]}")
            model.bank_h[si, ids] = query
            model.bank_ok[si, ids] = True
            if "match_cur" in out:
                model.match_h[si, ids] = out["match_cur"].float()
                model.match_ok[si, ids] = True
        log(f"[{phase}] {sub} | {int(model.bank_ok[si].sum())} bank references")

    if final and int(model.bank_ok.sum()) != total:
        raise ValueError("Final Bank coverage differs from training subject/UID pairs")
    common = int(model.bank_ok.all(0).sum())
    if roi and common < 2:
        raise ValueError("ROI matching needs at least two shared training UIDs")
    if final:
        log(f"[BANK-FINAL] 재구성 완료 | 훈련 응답 {total}개 | 공통 참조 객체 {common}/{len(dataset.keys)}")
    else:
        model.train()
        log(f"[BANK] 준비 완료 | 공통 참조 객체 {common}/{len(dataset.keys)}")


# endregion


# region Optimization, losses and validation


def optimizer(model, args):
    # ROI models define their own trainable layers before the optimizer is built.
    if model.finetuning and model.match_in != "roi":
        prefixes = (
            "match_lin.",
            "match_bn.",
            "bank_t",
            "subj_proj.",
            "subj_cls.",
            "film.",
            "dec.",
            "tok_out.",
            "query",
            "type_emb",
            "bri.",
        )
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith(prefixes))
    params = [p for name, p in model.named_parameters() if p.requires_grad and name != "bank_t"]
    groups = [{"params": params}]
    if hasattr(model, "bank_t"):
        groups.append({"params": [model.bank_t], "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)

    def schedule(step):
        return (
            min(1, (step + 1) / args.warmup)
            * 0.5
            * (1 + math.cos(math.pi * min(1, step / args.max_step)))
        )

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, schedule)


def prism_losses(out, batch, proto_temp=0.07):
    """Token, class, appearance, optional brightness and subject losses."""

    L = {}
    out = {
        k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
        for k, v in out.items()
    }
    tgt = batch["cond_tokens"].float()
    if out["cond_tokens"].shape != tgt.shape:
        raise ValueError(f"Decoder and DINO target shapes differ: {out['cond_tokens'].shape} vs {tgt.shape}")
    L["tok_mse"] = F.mse_loss(out["cond_tokens"], tgt)
    L["tok_cos"] = (1 - F.cosine_similarity(out["cond_tokens"], tgt, dim=-1)).mean()
    logits = out["sem_clip"] @ batch["prototypes"].t() / proto_temp
    L["proto"] = F.cross_entropy(logits, batch["cls"])
    L["proto_acc"] = (logits.argmax(-1) == batch["cls"]).float().mean()
    z = torch.zeros((), device=tgt.device)

    if "app" in out and "app" in batch:
        m = batch["app_ok"].float()[:, None]
        L["app"] = ((out["app"] - batch["app"].float()) ** 2 * m).sum() / (m.sum() * 2).clamp_min(1)
    else:
        L["app"] = z

    if "bri" in out and "bri" in batch:
        m = batch["bri_ok"].float()
        L["bri"] = ((out["bri"].float() - batch["bri"].float()) ** 2 * m).sum() / m.sum().clamp_min(
            1
        )
    else:
        L["bri"] = z

    if "subj_logit" not in out:
        L["subj"] = z
    elif out["subj_logit"].shape[-1] > 1:
        L["subj"] = F.cross_entropy(out["subj_logit"], batch["subj"])
        L["subj_acc"] = (out["subj_logit"].argmax(-1) == batch["subj"]).float().mean()
    else:
        L["subj"] = out["subj_logit"].sum() * 0
        L["subj_acc"] = z
    return L


def loss_terms(out, batch, args):
    """Collect scalar losses and Bank diagnostics shared across stages."""
    losses = prism_losses(out, batch)
    if "subj_logit" not in out:
        losses.pop("subj")
    if args.stage != "a19":
        losses.pop("bri")
    for name in ("w_ent", "w_max", "r_mean", "tau"):
        losses[name] = out["bank_" + name].detach()
    return losses


@torch.no_grad()
def validate(model, loader, args, loss_fn):
    model.eval()
    totals = {}
    for batch in loader:
        total, losses = loss_fn(model, batch, args)
        for name, value in {"total": total, **losses}.items():
            totals[name] = totals.get(name, 0.0) + float(value)
    model.train()
    return {k: v / len(loader) for k, v in totals.items()}


# endregion


# region Training loop and checkpoints


def _link_checkpoint(source, destination):
    """Use one copy of a checkpoint on disk when the filesystem permits it."""
    with TemporaryDirectory(dir=destination.parent, prefix=".ckpt-") as folder:
        alias = Path(folder) / destination.name
        try:
            os.link(source, alias)
        except OSError:
            shutil.copyfile(source, alias)
        alias.replace(destination)


def _save_checkpoint(payload, destination, *, latest=None):
    """Publish complete files only. Updating latest never writes into a previous step."""
    save_torch(payload, destination)
    if latest is not None:
        _link_checkpoint(destination, latest)


def run_training(args):
    _log(f"[INIT] {args.stage.upper()} | 출력 폴더 준비 중 | {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "progress.log"
    with path.open("a", encoding="utf-8") as stream:
        log = partial(_log, stream=stream)
        started = time.monotonic()
        log(f"[INIT] {time.strftime('%Y-%m-%d')} | {args.stage.upper()} | "
            f"장치 {args.device} | 배치 {args.bs} | workers {args.workers} | "
            f"최대 {args.max_step} step | 재개 {bool(args.resume)}")
        log(f"[INIT] 진행 로그 | {path}")
        try:
            _run_training(args, log)
        except KeyboardInterrupt:
            log(f"[STOP] 사용자가 중단했습니다 | 경과 {_duration(time.monotonic() - started)}")
            raise
        except Exception as exc:
            log(f"[ERROR] {type(exc).__name__} | {exc}")
            raise
        log(f"[DONE] {args.stage.upper()} 완료 | 총 경과 {_duration(time.monotonic() - started)}")


def _run_training(args, log):
    if args.stage == "s3":
        from train.train_s3 import train
    elif args.stage == "a19":
        from train.train_a19 import train
    else:
        raise ValueError(f"Unsupported training stage: {args.stage}")
    return train(args, log)


@dataclass
class TrainingData:
    subjects: list[str]
    dataset: ShapeSet
    train_loader: DataLoader
    test_loader: DataLoader | None
    paths: list[str | Path]
    encoders: list[torch.nn.Module]
    masks: np.ndarray | None
    save_steps: set[int]


def prepare_data(args, log):
    """Build the splits, check ROI identities and load frozen ViTs once."""
    log(f"[INIT] 난수 시드 {args.seed} | 피험자 {args.subs}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    latest = args.out_dir / "model_latest.pt"
    resume_from = getattr(args, "resume_from", None)
    if latest.exists() and (not args.resume or resume_from is not None):
        raise FileExistsError(f"{latest} exists, use --resume or a fresh --out_dir")
    if args.resume and not (resume_from or latest).is_file():
        raise FileNotFoundError(f"Missing resume checkpoint: {resume_from or latest}")
    subjects = args.subs.split(",")
    app_file = args.app_tgt or args.tgt / "app_target.npz"
    log(f"[DATA] 외형 타깃 로딩 중 | {app_file}")
    app = targets(app_file, "app")
    log(f"[DATA] 외형 타깃 로딩 완료 | {len(app)}개")
    bri = None
    if args.stage == "a19":
        bri_file = args.bri_tgt or args.tgt / "bri_target.npz"
        log(f"[DATA] 밝기 타깃 로딩 중 | {bri_file}")
        bri = targets(bri_file, "bri")
        log(f"[DATA] 밝기 타깃 로딩 완료 | {len(bri)}개")
    save_steps = {int(s) for s in args.save_steps.split(",") if s.strip()}
    train = ShapeSet(args, "train", subjects, app, bri, log=log)
    log("[DATA] 학습 DataLoader 구성 중")
    tl = DataLoader(
        train,
        batch_sampler=BalancedBatches(train.items, args.bs),
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
    )
    vl = None
    if args.val_every:
        test = ShapeSet(args, "test", subjects, app, bri, log=log)
        if {k.split("/")[1] for k in train.keys} & {k.split("/")[1] for k in test.keys}:
            raise ValueError("Training and test lists overlap")
        vl = DataLoader(test, batch_size=args.bs, num_workers=args.workers)
    log(f"[DATA] DataLoader 준비 완료 | 학습 {len(tl)}배치/epoch | "
        f"검증 {len(vl) if vl is not None else 0}배치")
    paths = encoder_paths(args, subjects)
    roi = getattr(args, "roi_masks", None) is not None
    masks = None
    if roi:
        log(f"[ROI] 마스크 로딩 및 훈련 UID 검증 중 | {args.roi_masks}")
        from train.roi_masks import load_masks
        available = {sub: [] for sub in subjects}
        for sid, obj in train.items:
            available[subjects[sid]].append(train.keys[obj])
        masks = load_masks(args.roi_masks, subjects, train.keys, available_keys=available)
        common = set.intersection(*(set(keys) for keys in available.values()))
        if len(common) < 2:
            raise ValueError("ROI matching needs at least two shared training UIDs")
        log(f"[ROI] 마스크 확인 완료 | shape={tuple(masks.shape)} | "
            f"공통 객체 {len(common)}/{len(train.keys)}")
        if len(subjects) == 1:
            log("[ROI] 단일 피험자 | 피험자 간 비교 생략")
    distinct = list(dict.fromkeys(paths))
    log(f"[ViT] 동결 인코더 로딩 중 | 파일 {len(distinct)}개 | "
        + " / ".join(str(p) for p in distinct))
    encoders = load_encoders(paths, args.repo)
    log(f"[ViT] 로딩 완료 | 피험자 {len(encoders)}명")
    return TrainingData(subjects, train, tl, vl, paths, encoders, masks, save_steps)


def read_checkpoint(model, data, args, log):
    """Validate model, subject, reference, mask and stage compatibility."""
    latest = args.out_dir / "model_latest.pt"
    resume_from = getattr(args, "resume_from", None)
    if not args.resume and not args.init_from:
        raise ValueError(f"Missing initial checkpoint for {args.stage}.")
    source = (resume_from or latest) if args.resume else args.init_from
    log(f"[CKPT] 체크포인트 로딩 중 | {source}")
    ck = torch.load(source, map_location="cpu", weights_only=True)
    if args.resume:
        if not {"step", "opt", "sched"}.issubset(ck):
            raise ValueError(
                f"{source} contains no full training state. Use model_latest.pt or a "
                "resumable step checkpoint. Older weights-only snapshots cannot resume."
            )
        if ck.get("args", {}).get("stage", args.stage) != args.stage:
            raise ValueError(f"{source} is not a checkpoint for stage {args.stage}")
    load_stage(model, ck, args.stage, data.subjects, data.dataset.keys, args.resume)
    log(f"[CKPT] 가중치 복원 완료 | {Path(source).name}")
    if args.resume and args.max_step < ck["step"]:
        raise ValueError("--max_step is less than the saved step")
    return ck


def restore_optimizer(ck, opt, sched, log):
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    step = ck["step"]
    log(f"[BANK] 체크포인트의 Bank 재사용 | 초기화 생략 | 복원 step {step}")
    return step


def mark_rebuilt(payload):
    """Tag only successfully refreshed inference checkpoints."""
    payload.update(bank_rebuilt=True, bank_rebuilt_step=payload["step"],
                   bank_pairs=int(payload["model"]["bank_ok"].sum()))


def checkpoint_writer(args, data, model, opt, sched, log):
    latest = args.out_dir / "model_latest.pt"
    roi = data.masks is not None
    if roi:
        from train.roi_masks import ROI_NAMES

    # Avoid embedding machine-specific paths in shareable checkpoints.
    settings = {
        k: v
        for k, v in vars(args).items()
        if not isinstance(v, Path) and k not in ("enc_path", "enc_dir", "repo", "command")
    }
    if roi:
        settings.update(arch=model.arch, match_in="roi", bank_temp=0, lam_subj=0.0,
                        app_in="roi_profile", sem_clip="roi_profile", film=0)
    else:
        settings.update(
            in_norm=1,
            feat_norm=1,
            vit_lin=32,
            per_subject=1,
            arch="fig",
            mem="branch",
            sem_clip="front",
            var_heads="none",
            sem_block=2,
            v_patch=0,
            bank=1,
            app_in="v",
            match_in=model.match_in,
            bank_temp=int(model.finetuning),
            lam_bri=args.lam_bri if args.stage == "a19" else 0.0,
        )

    def snapshot(step, name, resume_state=False, *, update_latest=False, rebuilt=False):
        payload = {
            "model": model.trainable_state_dict(),
            "args": settings,
            "step": step,
            "subs": data.subjects,
            "classes": SYN,
            "references": data.dataset.keys,
            "enc_paths": [Path(p).name for p in data.paths],
        }
        if rebuilt:
            mark_rebuilt(payload)
        if roi:
            payload["roi_names"] = list(ROI_NAMES)
        if resume_state:
            payload.update(opt=opt.state_dict(), sched=sched.state_dict())
        destination = args.out_dir / name
        log(f"[CKPT] step {step} | 저장 중 | {destination}")
        _save_checkpoint(payload, destination, latest=latest if update_latest else None)
        updated = f" | {latest.name} 갱신" if update_latest else ""
        log(f"[CKPT] 저장 완료 | {name}{updated}")

    return snapshot


def metrics_file(args, step, log):
    log_file = args.out_dir / "train_log.csv"
    log(f"[TRAIN] 학습 준비 완료 | step {step}/{args.max_step} | "
        f"출력 간격 {args.print_every} step | 지표 {log_file}")
    if step < args.max_step:
        log(f"[TRAIN] step {step + 1} | 첫 학습 배치 로딩 중")
    return log_file.open("a", newline="", encoding="utf-8")


def write_metrics(stream, step, split, values, lr):
    """Preserve the v5 CSV schema when appending after resume."""
    row = {"step": step, "split": split, **{k: float(v) for k, v in values.items()}, "lr": lr}
    writer = csv.DictWriter(stream, fieldnames=list(row))
    if stream.tell() == 0:
        writer.writeheader()
    writer.writerow(row)
    stream.flush()
    return row


def basic_report(stream, log, step, split, values, lr):
    row = write_metrics(stream, step, split, values, lr)
    log(f"[TRAIN] {split} step {step} | loss {row['total']:.5f} | "
        f"class accuracy {row['proto_acc']:.3f}")


# endregion


# region A11 text SLat flow matching


def _slat_normalization(text, image):
    """Require matching finite, channel-wise statistics from both pipelines."""

    def stats(norm):
        try:
            mean, std = (torch.tensor(norm[k], dtype=torch.float32) for k in ("mean", "std"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Expected channel-wise SLat mean and std") from exc
        if mean.ndim != 1 or not mean.numel() or mean.shape != std.shape:
            raise ValueError("Invalid SLat mean or std shape")
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError("SLat statistics must be finite with positive std")
        return mean, std

    mean, std = stats(text)
    image_mean, image_std = stats(image)
    if (
        mean.shape != image_mean.shape
        or not torch.allclose(mean, image_mean)
        or not torch.allclose(std, image_std)
    ):
        raise ValueError("Incompatible image/text SLat normalization")
    return mean, std


@torch.no_grad()
def _text_flow(args):
    """Keep just the text flow and cached prompts on GPU. Read image metadata only."""
    from inference import _trellis_class

    if not torch.cuda.is_available():
        raise ValueError("A11 training needs CUDA-enabled PyTorch and a compatible GPU.")
    _trellis_class(args)
    from trellis.modules import sparse
    from trellis.pipelines import TrellisTextTo3DPipeline

    image_config = Path(args.model).expanduser() / "pipeline.json"
    if not image_config.parent.is_dir():
        from huggingface_hub import hf_hub_download

        image_config = Path(hf_hub_download(str(args.model), "pipeline.json"))
    image = json.loads(image_config.read_text(encoding="utf-8"))["args"]["slat_normalization"]
    text = TrellisTextTo3DPipeline.from_pretrained(str(args.text_model))
    mean, std = _slat_normalization(text.slat_normalization, image)
    text.text_cond_model["model"].cuda().eval()
    prompts = text.encode_text([category_prompt(syn) for syn in SYN]).float().cuda()
    null = text.text_cond_model["null_cond"][0].float().cuda()
    flow = text.models["slat_flow_model"]
    del text
    if flow.in_channels != len(mean):
        raise ValueError("SLat channel count differs from text flow input")
    flow.convert_to_fp32()
    flow.use_fp16, flow.dtype = False, torch.float32
    return flow.cuda().eval(), sparse, dict(zip(SYN, prompts)), null, mean.cuda(), std.cuda()


def _slat_batch(uids, load, mean, std):
    coords, features = [], []
    for index, uid in enumerate(uids):
        c, f = load(uid)
        coords.append(F.pad(torch.from_numpy(c), (1, 0), value=index))
        features.append(torch.from_numpy(f))
    clean = (torch.cat(features).to(mean.device) - mean) / std
    return torch.cat(coords).to(mean.device), clean


def _flow_pair(coords, clean, times, noise):
    """Broadcast one time per object over all of its sparse coordinates."""
    sigma = 1e-5
    t = times[coords[:, 0].long(), None]
    noisy = (1 - t) * clean + (sigma + (1 - sigma) * t) * noise
    return noisy, (1 - sigma) * noise - clean


def _frozen_hash(flow):
    digest = hashlib.sha256()
    for p in flow.parameters():
        if not p.requires_grad:
            digest.update(p.detach().cpu().contiguous().numpy())
    return digest.hexdigest()


def _save_lora(args, flow, adapters, tag):
    """Write CPU tensors and primitive configuration values for weights_only loading."""
    settings = {k: v for k, v in vars(args).items() if type(v) in (bool, int, float)}
    settings["text_model"] = str(args.text_model)
    state = {name: p.detach().cpu() for name, p in adapters.items()}
    for prefix, payload in (
        ("lora", {**state, "args": settings}),
        ("ft", merged_lora_weights(flow)),
    ):
        dest = args.out / f"{prefix}_{tag}.pt"
        temp = dest.with_suffix(".pt.tmp")
        torch.save(payload, temp)
        temp.replace(dest)


def run_text_lora(args):
    """Fit shared cross-attention adapters using only SLat targets and GT synsets."""
    if min(args.steps, args.batch_size, args.accum, args.val_every, args.rank) < 1:
        raise ValueError("A11 step counts, batch size, accumulation and rank must be positive")
    if not (0 <= args.ema < 1 and 0 <= args.p_drop_txt <= 1 and 0 < args.learning_rate < math.inf):
        raise ValueError("Invalid A11 EMA, text dropout or learning rate")
    if not args.check and (args.out / "ft_best.pt").exists():
        raise FileExistsError(f"{args.out}/ft_best.pt exists. Use a fresh a11.out directory.")
    train, val, categories = slat_splits(args)
    flow, sparse, prompts, null, mean, std = _text_flow(args)
    device = mean.device
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    @lru_cache(maxsize=128)
    def load(uid):
        return load_slat(args.latents / f"{uid}.npz", len(mean))

    for uid in train + val:
        load(uid)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.train_list is None:
        for split, uids in (("train", train), ("val", val)):
            (args.out / f"slat_{split}.txt").write_text("\n".join(uids) + "\n", encoding="utf-8")
    print(f"A11 | {len(train)} train, {len(val)} validation | {len(mean)} channels", flush=True)

    def batch(uids):
        cond = torch.stack([prompts[categories[uid]] for uid in uids])
        coords, clean = _slat_batch(uids, load, mean, std)
        return coords, clean, cond

    def predict(coords, noisy, times, cond):
        with autocast(device):
            x = sparse.SparseTensor(feats=noisy, coords=coords)
            return flow(x, 1000 * times, cond).feats.float()

    # Fixed per-object validation draws, independent of training and text dropout.
    generator = torch.Generator().manual_seed(123)
    times = torch.cat([torch.randn(1, generator=generator) for _ in val])
    times = torch.sigmoid(times + 1).to(device)

    @torch.no_grad()
    def validate_text(with_null=True):
        flow.eval()
        losses = []
        for i, uid in enumerate(val):
            coords, clean, cond = batch([uid])
            g = torch.Generator(device=device).manual_seed(1000 + i)
            noise = torch.randn(clean.shape, generator=g, device=device)
            t = times[i : i + 1]
            noisy, target = _flow_pair(coords, clean, t, noise)
            conditions = (cond, null[None]) if with_null else (cond,)
            losses.append(
                [F.mse_loss(predict(coords, noisy, t, c), target).item() for c in conditions]
            )
        if not np.isfinite(losses).all():
            raise ValueError("Non-finite A11 validation loss")
        return np.mean(losses, axis=0).tolist()

    if args.check:
        with torch.no_grad():
            coords, clean, cond = batch(val[:1])
            t = torch.tensor([0.6], device=device)
            noisy, _ = _flow_pair(coords, clean, t, torch.randn_like(clean))
            probe = (coords, noisy, t, cond)
            original = predict(*probe)

    adapters = inject_lora(flow, args.rank, args.alpha)
    frozen = _frozen_hash(flow)
    if args.check:
        with torch.no_grad():
            zero = (predict(*probe) - original).abs().max().item()
            matrices = [p for name, p in adapters.items() if name.endswith(".lora_B")]
            for p in matrices:
                p.normal_(std=1e-3)
            changed = (predict(*probe) - original).abs().max().item()
            for p in matrices:
                p.zero_()
        if zero != 0 or not 0 < changed < math.inf:
            raise ValueError(
                f"A11 adapter check failed: initial diff={zero}, random diff={changed}"
            )
        txt, empty = validate_text()
        report = {
            "maxdiff_lora0_vs_base": zero,
            "maxdiff_lora_rand_vs_base": changed,
            "out_absmean": original.abs().mean().item(),
            "val_txt": txt,
            "val_null": empty,
            "frozen_sig": frozen,
        }
        (args.out / "check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("A11_CHECK_DONE", json.dumps(report), flush=True)
        return

    if args.grad_ckpt:
        from torch.utils.checkpoint import checkpoint

        for block in flow.blocks:
            block.forward = partial(checkpoint, block.forward, use_reentrant=False)
    opt = torch.optim.AdamW(adapters.values(), lr=args.learning_rate, weight_decay=0.0)
    ema = {name: p.detach().clone() for name, p in adapters.items()}

    @torch.no_grad()
    def swap_ema():
        for name, p in adapters.items():
            saved = p.detach().clone()
            p.copy_(ema[name])
            ema[name] = saved

    def save_best(step, txt, empty):
        _save_lora(args, flow, adapters, "best")
        best = {
            "step": step,
            "val": txt,
            "val_txt": txt,
            "val_null": empty,
            "improved": step > 0,
            "baseline": baseline,
            "frozen_sig": frozen,
            "text_model": str(args.text_model),
        }
        (args.out / "best.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
        return best

    def shuffled_uids():
        while True:
            rng.shuffle(train)
            yield from train

    samples = shuffled_uids()
    with (args.out / "train_log.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("step", "loss", "sec_per_step", "val_online", "val_ema", "val_ema_null", "max_mem_gb")
        )
        baseline, empty = validate_text()
        best = save_best(0, baseline, empty)
        writer.writerow((0, None, None, baseline, baseline, empty, None))
        stream.flush()
        print(f"A11 step 0 | val_txt {baseline:.6f} | val_null {empty:.6f}", flush=True)
        start = time.monotonic()
        losses = []
        for step in range(1, args.steps + 1):
            flow.train()
            opt.zero_grad(set_to_none=True)
            for _ in range(args.accum):
                coords, clean, cond = batch([next(samples) for _ in range(args.batch_size)])
                cond[torch.rand(len(cond), device=device) < args.p_drop_txt] = null
                t = torch.sigmoid(torch.randn(len(cond), device=device) + 1)
                noisy, target = _flow_pair(coords, clean, t, torch.randn_like(clean))
                loss = F.mse_loss(predict(coords, noisy, t, cond), target)
                (loss / args.accum).backward()
                losses.append(loss.item())
            torch.nn.utils.clip_grad_norm_(adapters.values(), 1.0, error_if_nonfinite=True)
            opt.step()
            for name, p in adapters.items():
                ema[name].lerp_(p.detach(), 1 - args.ema)

            online = txt = empty = None
            if step % args.val_every == 0 or step == args.steps:
                (online,) = validate_text(with_null=False)
                swap_ema()
                try:
                    txt, empty = validate_text()
                    if txt < best["val"]:
                        best = save_best(step, txt, empty)
                    if step == args.steps:
                        _save_lora(args, flow, adapters, step)
                finally:
                    swap_ema()
            if step % 50 == 0 or txt is not None:
                elapsed = (time.monotonic() - start) / step
                memory = torch.cuda.max_memory_allocated() / 2**30
                loss_mean = float(np.mean(losses))
                writer.writerow((step, loss_mean, elapsed, online, txt, empty, memory))
                stream.flush()
                suffix = "" if txt is None else f" | val_txt {txt:.6f} | val_null {empty:.6f}"
                print(f"A11 step {step}/{args.steps} | loss {loss_mean:.6f}{suffix}", flush=True)
                losses.clear()
    if _frozen_hash(flow) != frozen:
        raise RuntimeError("Frozen A11 text flow weights changed during training")
    if not best["improved"]:
        print("Warning: validation did not improve. ft_best.pt contains step 0 weights.")
    print("A11_TRAIN_DONE", json.dumps(best), flush=True)


# endregion
