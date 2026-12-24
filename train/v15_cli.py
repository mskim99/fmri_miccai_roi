"""V15 shares the server YAML and raw G33 inputs, but no V14 worker or checkpoint."""

from __future__ import annotations

import argparse
import importlib
import math
import sys
from pathlib import Path

from train.run_io import log_line

VARIANTS = {"base": "v15base", "a": "v15a", "ab": "v15ab"}


def _variant(value):
    value = value.lower().replace("-", "").replace("+", "").removeprefix("v15")
    if value not in VARIANTS:
        raise argparse.ArgumentTypeError("choose base, a or ab")
    return value


def options(argv, cfg, helpers):
    c = cfg.config
    v = c.get("v15") or {}
    if not hasattr(v, "get"):
        raise ValueError("Expected a YAML mapping for v15")
    if v.get("init_from") or v.get("base_checkpoint") or v.get("bank_from"):
        raise ValueError("V15 does not accept an initialization checkpoint or external Bank.")
    p = argparse.ArgumentParser(
        prog="prism.py v15",
        description="Train V15 from scratch. DINO is always read-only.",
        allow_abbrev=False,
    )
    p.add_argument("command", choices=("v15",))
    p.add_argument("--config", type=Path, default=cfg.source)
    p.add_argument("--variant", required=True, type=_variant, metavar="{base,a,ab}")
    mode = p.add_mutually_exclusive_group()
    for name in ("dry-run", "check-imports", "check"):
        mode.add_argument("--" + name, action="store_true")
    p.add_argument("--resume", action="store_true", help="Only this V15 run's state_latest.pt")
    p.add_argument("--subs", default=helpers.csv_option(v.get("subjects", c.method_cd.subjects)))
    p.add_argument("--gpu", type=int)
    p.add_argument("--device")
    p.add_argument("--g33-encoder", default=c.g33.encoder)
    p.add_argument("--mask-tau", type=float, default=c.g33.mask_tau)
    m = p.add_mutually_exclusive_group()
    m.add_argument("--atlas-dir", type=Path)
    m.add_argument("--roi-masks", type=Path)
    p.add_argument(
        "--out",
        type=Path,
        default=v.get("out"),
        help="Parent directory. v15base/v15a/v15ab is always appended.",
    )
    p.add_argument("--cache-dir", type=Path, default=v.get("cache_dir"))
    p.add_argument("--dino", type=Path, default=c.g33.dino)
    p.add_argument("--dino-read-only", action="store_true", default=True)
    p.add_argument(
        "--app-tgt", type=Path, default=v.get("app_tgt") or (c.get("training") or {}).get("app_tgt")
    )
    p.add_argument("--prototypes", type=Path, default=v.get("prototypes"))
    p.add_argument("--clip-model", default=c.clip.model)
    p.add_argument("--clip-pretrained", default=c.clip.pretrained)
    for key, kind, default in (
        ("g33_bs", int, c.method_cd.g33_bs),
        ("steps", int, 20000),
        ("bank_warmup", int, None),
        ("joint_start", int, None),
        ("bs", int, None),
        ("accum", int, 1),
        ("seed", int, 1),
        ("lr", float, 1e-4),
        ("save_every", int, 500),
        ("log_every", int, 20),
        ("val_every", int, 500),
        ("hold", float, 0.0),
    ):
        p.add_argument("--" + key.replace("_", "-"), type=kind, default=v.get(key, default))
    for key, default in (("bf16", True), ("cache_dino", False)):
        p.add_argument(
            "--" + key.replace("_", "-"),
            action=argparse.BooleanOptionalAction,
            default=v.get(key, default),
        )
    a = p.parse_args(argv)
    a.subjects = helpers._names(a.subs)
    a.peers = a.subjects
    if a.gpu is None:
        a.device = a.device or c.get("device")
        a.gpu = int(v.get("gpu", c.method_cd.gpu))
    elif a.device and a.device.startswith("cuda:") and a.device != f"cuda:{a.gpu}":
        p.error("Conflicting --gpu and --device")
    if a.gpu < 0:
        p.error("Use a nonnegative GPU index")
    if a.device in (None, "cuda"):
        a.device = f"cuda:{a.gpu}"
    if a.device != "cpu" and not (a.device.startswith("cuda:") and a.device[5:].isdigit()):
        p.error("Use --device cpu or cuda:N")
    a.data_root = cfg.data
    path = helpers.optional_path
    a.targets = path(c.paths.targets)
    outputs = path(c.paths.outputs)
    a.app_tgt = path(a.app_tgt) or a.targets / "app_target.npz"
    a.prototypes = path(a.prototypes)
    a.dino = path(a.dino)
    if a.dino is None:
        p.error("Set g33.dino or --dino")
    a.out = (path(a.out) or outputs / "roi_prism_v15") / VARIANTS[a.variant]
    a.bank_dir = a.out / "roi_bank"
    a.cache_dir = path(a.cache_dir) or outputs / "v15_vit_cache"
    if not a.clip_model or not a.clip_pretrained:
        p.error("Set clip.model and clip.pretrained")
    a.clip_pretrained = str(Path(a.clip_pretrained).expanduser())
    helpers._configure_g33_encoder(c, a)
    for dst in (a.out, a.cache_dir):
        if dst.resolve().is_relative_to(a.dino.resolve()):
            p.error("Choose --out and --cache-dir outside the read-only DINO directory")
    if a.cache_dir.resolve().is_relative_to(a.out.resolve()) or a.out.resolve().is_relative_to(
        a.cache_dir.resolve()
    ):
        p.error("Keep the frozen ViT cache separate from the experiment directory")
    if a.bs is None:
        a.bs = 2 * len(a.subjects)
    if a.bs < 2 or a.bs % len(a.subjects):
        p.error("--bs is the total microbatch. Use at least 2 and a multiple of the subject count.")
    if (
        a.steps < 3
        or min(a.accum, a.g33_bs, a.log_every, a.save_every) < 1
        or a.val_every < 0
        or not 0 <= a.hold < 1
        or not 0 <= a.seed < 2**32
        or not math.isfinite(a.lr)
        or a.lr <= 0
    ):
        p.error(
            "Invalid training settings. Need >=3 steps, positive intervals/bs/lr and 0<=hold<1."
        )
    if a.bank_warmup is None:
        a.bank_warmup = max(1, a.steps // 10)
    if a.joint_start is None:
        a.joint_start = max(a.bank_warmup + 2, a.steps // 2 + 1)
    if not 1 <= a.bank_warmup < a.joint_start - 1 < a.steps:
        p.error("Require 1 <= bank-warmup < joint-start - 1 < steps for 3 nonempty phases")
    return a


def split(args):
    from preprocess import SYN, _exclude_test, read_keys
    from train.g33_feat import split_keys

    keys = read_keys(args.data_root, "train")
    by_uid = {k.split("/")[1]: k for k in keys}
    if any(k.split("/")[0] not in SYN for k in keys):
        raise ValueError("Unknown synset in core_train_list.txt")
    _exclude_test(args.data_root, list(by_uid))
    refs, held = split_keys(keys, args.hold)
    if len(refs) < 3:
        raise ValueError(
            "Need at least 3 train references after holdout for self-excluded matching"
        )
    return [by_uid[u] for u in refs], [by_uid[u] for u in held]


def verify_imports():
    # Import the whole training path here, including the ViT's lazy dependency.
    # Optional CLIP and image processing libraries depend on the selected targets.
    for name in (
        "numpy",
        "torch",
        "omegaconf",
        "timm.models.vision_transformer",
        "preprocess",
        "train.model",
        "train.g33_feat",
        "train.g33_encoder",
        "train.roi_masks",
        "train.v4_sampling",
        "train.v15_cache",
        "train.v15_model",
        "train.v15_targets",
        "train.v15_train",
    ):
        try:
            importlib.import_module(name)
        except (ImportError, RuntimeError, OSError) as exc:
            raise ValueError(f"Import failed for {name} under {sys.executable}: {exc}") from exc


def run(argv, cfg, helpers):
    a = options(argv, cfg, helpers)
    log_line(f"[V15] variant={a.variant} | {a.device} | {','.join(a.subjects)} | out={a.out}")
    log_line(
        f"[V15] source={'same-run resume' if a.resume else 'scratch'} | "
        f"G33={'same run' if a.resume else 'new'} {a.bank_dir} | ViT={a.cache_dir}"
    )
    log_line(
        f"[V15] DINO read-only={a.dino} | fMRI={a.data_root} | ROI={a.atlas_dir or a.roi_masks}"
    )
    log_line(
        f"[V15] phase1=1..{a.bank_warmup} phase2={a.bank_warmup + 1}..{a.joint_start - 1} "
        f"phase3={a.joint_start}..{a.steps} | per subject/step={a.bs * a.accum // len(a.subjects)} "
        f"| save_every={a.save_every} log_every={a.log_every} hold={a.hold}"
    )
    if a.dry_run:
        return
    verify_imports()
    if a.check_imports:
        log_line(
            "[OK] Core V15 imports passed. Use --check for data-dependent libraries and files."
        )
        return
    import torch
    from train.v15_cache import validate_inputs
    from train.v15_targets import validate_targets
    from train.v15_train import train, check_run

    if a.device != "cpu":
        if torch.device(a.device).index >= torch.cuda.device_count():
            raise ValueError(f"Device {a.device} unavailable in {sys.executable}.")
        torch.cuda.set_device(a.device)
    refs, held = split(a)
    log_line(f"[V15] train={len(refs)} | validation={len(held)} | subjects={len(a.subjects)}")
    if a.check:
        check_run(a, refs, held)
        validate_inputs(a, refs, held)
        validate_targets(a, refs, held)
        log_line("[OK] Inputs checked. No Bank or training checkpoint written.")
        return
    train(a, refs, held)
