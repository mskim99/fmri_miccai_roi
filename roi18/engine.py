"""Independent run management, fit-only memory construction and feature evaluation."""

from __future__ import annotations

import csv
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F
from preprocess import SYN, read_keys
from train.model import _read_encoder
from . import inputs, metrics, targets
from .inference import predictions
from .model import Bank, V18, REGIONS, losses


def cohort(a):
    train = sorted(read_keys(a.data_root, "train"))
    if any(k.split("/")[0] not in SYN for k in train):
        raise ValueError("Unknown fMRI-Shape synset")
    rng = np.random.default_rng(a.seed)
    held = set()
    for syn in SYN:
        group = [k for k in train if k.startswith(syn + "/")]
        if not group:
            continue
        if len(group) - a.val_per_class < 6:
            raise ValueError(
                f"Need >=6 fit UIDs per class after validation split for {syn}"
            )
        held.update(rng.permutation(group)[: a.val_per_class].tolist())
    refs = [k for k in train if k not in held]
    labels = torch.tensor([SYN.index(k.split("/")[0]) for k in refs])
    if len(labels.unique()) < 2:
        raise ValueError("At least two training classes required")
    return refs, labels, sorted(held)


def _hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sources(a, refs):
    encoder = {str(p): _hash(p) for p in set(a.encoders.values())}
    return [
        inputs._source(a, s, refs, refs, encoder[str(a.encoders[s])], a.bf16)
        for s in a.subjects
    ]


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        fp = Path(tmp) / path.name
        if path.suffix == ".json":
            fp.write_text(
                json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
            )
        else:
            torch.save(value, str(fp))
        fp.replace(path)


def _read(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Verify --out, --variant and --steps.")
    return torch.load(str(path), map_location="cpu", weights_only=True)


@contextmanager
def _exclusive(folder, resume):
    # One trainer per variant directory. Kernel releases the lock on process exit.
    import fcntl

    folder.mkdir(parents=True, exist_ok=True)
    lockfile = folder / ".v18.lock"
    with lockfile.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Training already active in {folder}") from None
        if not resume and any(p != lockfile for p in folder.iterdir()):
            raise ValueError(
                "Fresh V18 run requires an empty --out. Use a new path, or --resume for this same run."
            )
        yield


def check(a, refs):
    inputs.validate(a, refs, refs)
    targets.validate(a, refs)
    if a.gt_dino:
        held = read_keys(a.data_root, "test")
        inputs.validate(a, refs, held)
        targets.validate(a, held, test=True)
        print(
            f"[OK] {len(held)} test UIDs | test DINO={a.gt_dino} | test CD={a.test_cd}"
        )
    for p in dict.fromkeys(a.encoders.values()):
        encoder, report = _read_encoder(p, SimpleNamespace(**a.encoder_config))
        print(f"[V18 ViT] {p} | {report}")
        del encoder
    print(
        f"[OK] {len(refs)} fit UIDs, {len(a.subjects)} subjects | mask source={a.atlas_dir or a.roi_masks} | train DINO={a.dino} | teacher={a.teacher}"
    )
    print(
        "[OK] Read-only preflight. No ROI bank, optimizer, metrics or meshes created."
    )


@torch.no_grad()
def fit_statistics(net, full, local, data):
    # Source mapping stays on the CPU. Accumulate in FP64, copy only fitted statistics.
    for i, (x, z) in enumerate(zip(full, local)):
        net.semantic.mean[i].copy_(torch.from_numpy(x.mean(0, dtype=np.float64)))
        net.semantic.std[i].copy_(
            torch.from_numpy(x.std(0, dtype=np.float64).clip(min=1e-4))
        )
        net.geometry.mean[i].copy_(torch.from_numpy(z.mean(0, dtype=np.float64)))
    total = torch.zeros_like(net.mean_dino, device="cpu")
    for block in data.split(32):
        total.add_(block.sum(0, dtype=torch.float32))
    net.mean_dino.copy_(total / len(data))


@torch.no_grad()
def refresh(net, local, device):
    """Rebuild every K with the current query encoder, never reuse G33 or V17."""
    result = torch.empty(
        len(local), len(local[0]), 6, 8, net.width, device=device, dtype=torch.float16
    )
    for s, array in enumerate(local):
        for start in range(0, len(array), 32):
            x = torch.from_numpy(array[start : start + 32].copy()).to(device)
            sid = torch.full((len(x),), s, dtype=torch.long, device=device)
            result[s, start : start + len(x)] = net.geometry(x, sid)
    if not result.isfinite().all():
        raise ValueError("Non-finite V18 keys")
    return result


def _new(a):
    return V18(a.variant, len(a.subjects), a.width, classes=len(SYN)).to(a.device)


def _bank(a, labels, keys, values):
    expected = (len(a.subjects), len(labels), 6, 8, a.width)
    if tuple(keys.shape) != expected or not keys.isfinite().all():
        raise ValueError("Invalid V18 keys")
    if a.variant == "ab":
        if (
            values is None
            or values.shape != (len(labels), 16, 128)
            or not values.isfinite().all()
        ):
            raise ValueError("Invalid A+B reference values")
    elif values is not None:
        raise ValueError("V18-A cannot use DINO reference values")
    return Bank(
        keys.to(a.device),
        F.one_hot(labels, len(SYN)).float().to(a.device),
        None if values is None else values.to(a.device),
    )


def _restore(a, refs, labels, meta, step, net):
    path = a.out / "roi_bank" / "bank.pt"
    if _hash(path) != meta["bank_sha256"]:
        raise ValueError("V18 bank changed or belongs to another run")
    bank = _read(path)
    snap = _read(a.out / f"decoder_{step}.pt")
    if any(
        obj["run_id"] != meta["run_id"] or obj["variant"] != a.variant
        for obj in (bank, snap)
    ):
        raise ValueError("Checkpoint/bank run identity mismatch")
    if (
        snap["step"] != step
        or bank["refs"] != refs
        or bank["subjects"] != a.subjects
        or not torch.equal(bank["labels"], labels)
    ):
        raise ValueError("V18 checkpoint step, subjects or references changed")
    net.load_state_dict(snap["model"], strict=True)
    return _bank(a, labels, snap["keys"], bank["values"])


def _checkpoint(a, net, bank, step, run_id, opt):
    data = dict(step=step, run_id=run_id, variant=a.variant)
    target = a.out / f"decoder_{step}.pt"
    _write(target, dict(**data, model=net.state_dict(), keys=bank.keys.cpu()))
    _write(
        a.out / "state_latest.pt",
        dict(**data, optimizer=opt.state_dict(), checkpoint_sha256=_hash(target)),
    )
    print(f"[V18 saved] {target} | K synchronized at step {step}", flush=True)


class Triplets:
    """All fit UIDs seen every epoch. A randomized prefix pads the last triple."""

    def __init__(self, labels, seed):
        self.groups = [torch.where(labels == c)[0].numpy() for c in labels.unique()]
        self.size = sum((len(g) + 2) // 3 for g in self.groups)
        self.epoch = -1
        self.seed = seed

    def get(self, index):
        epoch, bucket = divmod(index, self.size)
        if self.epoch != epoch:
            rng = np.random.default_rng([self.seed, epoch])
            blocks = []
            for group in self.groups:
                rows = rng.permutation(group)
                rows = np.concatenate((rows, rows[: (-len(rows)) % 3]))
                blocks.append(rows.reshape(-1, 3))
            self.schedule = rng.permutation(np.concatenate(blocks))
            self.epoch = epoch
        return self.schedule[bucket]


def _batch(arrays, rows, device):
    return torch.from_numpy(np.concatenate([x[rows] for x in arrays])).to(device)


def _trim_log(path, step):
    if not path.is_file():
        return
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    if rows:
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(rows[0])
            writer.writerows(
                row
                for row in rows[1:]
                if len(row) == len(rows[0]) and row[0].isdigit() and int(row[0]) <= step
            )


def train(a, refs, labels, val):
    inputs.validate(a, refs, refs)
    train_data, dino_hash = targets.load_dino(a.dino, refs)
    dist = (
        targets.geometry(a, refs)
        if a.teacher == "cd"
        else targets.dino_geometry(train_data, labels)
    )
    full, local, tap_hash = inputs.prepare(a, refs, refs)
    net = _new(a)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    info = dict(
        schema="roi18.1",
        settings=a.settings,
        refs=refs,
        validation=val,
        sources=_sources(a, refs),
        frozen_signature=tap_hash,
        dino_sha256=dino_hash,
        teacher_sha256=hashlib.sha256(dist.numpy().tobytes()).hexdigest(),
    )
    if a.teacher == "cd":
        excluded = [
            refs[i] for i in torch.where(torch.isinf(dist.diagonal()))[0].tolist()
        ]
        if excluded:
            info["cd_excluded_keys"] = excluded
    manifest = a.out / "manifest.json"
    if a.resume:
        meta = json.loads(manifest.read_text())
        if any(meta.get(k) != v for k, v in info.items()):
            raise ValueError("Refusing resume after input/split/settings change")
        latest = _read(a.out / "state_latest.pt")
        start = latest["step"]
        if (
            latest["run_id"] != meta["run_id"]
            or latest["variant"] != a.variant
            or latest["checkpoint_sha256"] != _hash(a.out / f"decoder_{start}.pt")
        ):
            raise ValueError("Invalid resume state")
        if start >= a.steps:
            raise ValueError(
                f"Already at step {start}. --steps is an absolute endpoint."
            )
        bank = _restore(a, refs, labels, meta, start, net)
        opt.load_state_dict(latest["optimizer"])
        _trim_log(a.out / "train_log.csv", start)
    else:
        start = 0
        fit_statistics(net, full, local, train_data)
        values = (
            targets.values(train_data, labels, a.device) if a.variant == "ab" else None
        )
        keys = refresh(net, local, a.device)
        bank = _bank(a, labels, keys, values)
        run_id = uuid4().hex
        path = a.out / "roi_bank" / "bank.pt"
        _write(
            path,
            dict(
                run_id=run_id,
                variant=a.variant,
                subjects=a.subjects,
                refs=refs,
                labels=labels,
                initial_keys=keys.cpu(),
                values=values,
            ),
        )
        meta = dict(**info, run_id=run_id, bank_sha256=_hash(path))
        _write(manifest, meta)
        _checkpoint(a, net, bank, 0, run_id, opt)
        print(
            f"[V18 new bank] {path} | {run_id} | keys={tuple(keys.shape)} | values={values is not None}",
            flush=True,
        )
        del keys, values
    net.train()
    count = len(a.subjects)
    sid = torch.arange(count, device=a.device).repeat_interleave(3)
    sampler = Triplets(labels, a.seed)
    print(
        f"[V18 train] {a.name} | refs={len(refs)} | val={len(val)} | per subject/step={3 * a.accum}",
        flush=True,
    )
    with (a.out / "train_log.csv").open("a", newline="") as f:
        writer = None
        for step in range(start + 1, a.steps + 1):
            totals = {}
            opt.zero_grad(set_to_none=True)
            for micro in range(a.accum):
                rows = sampler.get((step - 1) * a.accum + micro)
                index = torch.from_numpy(rows).repeat(count)
                eligible = torch.ones(len(labels), dtype=torch.bool, device=a.device)
                eligible[index.to(a.device)] = False
                gt = labels[index].to(a.device)
                out = net(
                    _batch(full, rows, a.device),
                    _batch(local, rows, a.device),
                    sid,
                    bank,
                    eligible,
                )
                parts = losses(
                    out,
                    train_data[index].to(a.device),
                    gt,
                    dist[index].to(a.device),
                    eligible,
                )
                total = sum(parts.values())
                (total / a.accum).backward()
                acc = (out["logits"].detach().argmax(1) == gt).float().mean()
                for k, v in dict(total=total, **parts, top1=acc).items():
                    totals[k] = totals.get(k, 0) + v.detach() / a.accum
                del out, parts, total
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            save = step % a.save_every == 0 or step == a.steps
            if save or step % a.sync_every == 0:
                bank.keys = refresh(net, local, a.device)
            if save or step == start + 1 or step % a.log_every == 0:
                vals = {k: float(v) for k, v in totals.items()}
                row = dict(
                    step=step,
                    **vals,
                    grad_norm=float(norm),
                    lr=opt.param_groups[0]["lr"],
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    if f.tell() == 0:
                        writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(
                    f"[V18 {a.name}] {step}/{a.steps} "
                    + " ".join(f"{k}={v:.5f}" for k, v in vals.items()),
                    flush=True,
                )
            if save:
                _checkpoint(a, net, bank, step, meta["run_id"], opt)


def evaluate(a, refs, labels, val):
    meta = json.loads((a.out / "manifest.json").read_text())
    if (
        meta["refs"] != refs
        or meta["validation"] != val
        or meta["sources"] != _sources(a, refs)
    ):
        raise ValueError("Training fMRI, ViT, masks or validation split changed")
    keys = read_keys(a.data_root, "test") if a.split == "test" else val
    if not keys or {k.split("/")[1] for k in keys} & {k.split("/")[1] for k in refs}:
        raise ValueError("Empty evaluation or overlapping fit split")
    net = _new(a)
    bank = _restore(a, refs, labels, meta, a.steps, net)
    net.eval()
    targets.validate(a, keys, test=True)
    truth, digest = targets.load_dino(a.gt_dino, keys)
    cd = targets.geometry(a, keys, test=True).numpy() if a.test_cd else None
    full, local, sig = inputs.prepare(a, refs, keys)
    root = a.out / "reports"
    root.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest = root / f"{a.name}_step_{a.steps}_{a.split}_{a.command}_{stamp}"
    with TemporaryDirectory(dir=root, prefix=".scoring-") as tmp:
        report = Path(tmp) / "report"
        with TemporaryDirectory(dir=tmp) as scratch:
            runs = predictions(a, net, bank, full, local, keys, Path(scratch))
            row = metrics.score(
                report,
                a.subjects,
                keys,
                truth.numpy(),
                runs,
                a.command == "diagnose",
                cd,
                a.draws,
                a.seed,
            )
            if a.save_features:
                for s, run in zip(a.subjects, runs):
                    folder = report / "features" / s
                    folder.mkdir(parents=True)
                    for k, x in zip(keys, run["pred"]):
                        np.save(
                            folder / (k.split("/")[1] + ".npy"), x, allow_pickle=False
                        )
            del runs
        _write(
            report / "report.json",
            dict(
                run_id=meta["run_id"],
                variant=a.variant,
                step=a.steps,
                command=a.command,
                split=a.split,
                keys=keys,
                subjects=a.subjects,
                gt_dino=str(a.gt_dino),
                gt_dino_sha256=digest,
                layers=a.layers,
                input_signature=sig,
                geometry_reference=a.test_cd,
                draws=a.draws,
                seed=a.seed,
                training_teacher=a.teacher,
                training_cd_excluded_keys=meta.get("cd_excluded_keys", []),
            ),
        )
        report.rename(dest)
    print("[V18 MEAN]", row, flush=True)
    print("[V18 REPORT]", dest, flush=True)
    return row


def dispatch(a):
    if REGIONS != inputs.ROI_NAMES or REGIONS != metrics.ROI_NAMES:
        raise ValueError("Mismatched cortical ROI order across project modules")
    torch.manual_seed(a.seed)
    refs, labels, val = cohort(a)
    if a.command == "check":
        return check(a, refs)
    if a.command == "train":
        with _exclusive(a.out, a.resume):
            return train(a, refs, labels, val)
    return evaluate(a, refs, labels, val)
