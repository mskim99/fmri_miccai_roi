#!/usr/bin/env python3
"""Shared command line, defaults and execution of fMRI-Prism experiments.

Start with python prism.py --help. See train/pipeline.py for G33, V4 and A12,
preprocess.py for inputs, inference.py for 3D generation and evaluate.py for metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import mkdtemp

# Print before importing OmegaConf, NumPy or PyTorch. Leave JSON and help clean.
if __name__ == "__main__":
    _args = sys.argv[1:]
    if _args[:1] == ["--config"]:
        _args = _args[2:]
    elif _args and _args[0].startswith("--config="):
        _args = _args[1:]
    if (_args and _args[0] in ("s3", "a19", "train", "g33-v4-a12", "g33", "v4", "v4-encz", "v4-predict")
            and not {"--dry-run", "-h", "--help"}.intersection(_args)):
        print(f"[{time.strftime('%H:%M:%S')}] [INIT] {_args[0].upper()} 시작 | "
              f"기본 모듈 로딩 | Python {sys.executable}", flush=True)

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
from yaml import YAMLError

# Avoid bytecode files in the source checkout during normal CLI runs.
if __name__ == "__main__":
    sys.dont_write_bytecode = True

import preprocess
from train import pipeline
from train.run_io import fingerprint, record_run, write_report
from preprocess import is_component, read_keys, subject_folder

__all__ = ["Settings", "build_parser", "main"]

# Older notebooks imported the encoder and Prism from this entry point.
if __name__ != "__main__":
    from importlib.util import find_spec

    if find_spec("torch") is not None:
        from train.model import (
            EncoderConfig,
            Prism,
            build_from_ckpt,
            encoder_config,
            encoder_paths,
            fMRI_Encoder,
            load_encoders,
        )

        __all__ += [
            "EncoderConfig",
            "Prism",
            "build_from_ckpt",
            "encoder_config",
            "encoder_paths",
            "fMRI_Encoder",
            "load_encoders",
        ]


# region Experiment settings and stage defaults


ROOT = Path(__file__).resolve().parent
STAGES = {"s3": None, "a19": "s3"}  # Weight initialization order

# Legacy shell scripts can override a YAML value for one run.
ENV_KEYS = {
    "DR": "paths.data",
    "TGT": "paths.targets",
    "OUT": "paths.outputs",
    "LUMA": "paths.luma",
    "NAMES": "paths.names",
    "CKPT": "paths.checkpoint",
    "RUN": "paths.run",
    "ENC": "paths.encoder",
    "ENC_DIR": "paths.encoders",
    "SUB": "inference.subject",
    "SUBS": "training.subjects",
    "BS": "training.batch_size",
    "TRELLIS_IMAGE": "trellis.image_model",
    "TRELLIS_TEXT": "trellis.text_model",
    "TRELLIS_REPO": "trellis.repo",
    "EVAL_GPU": "evaluation.gpu",
    "TPY": "trellis.python",
}


def csv_option(value):
    """Accept YAML lists as well as the original comma-separated CLI format."""
    if not isinstance(value, str) and not OmegaConf.is_list(value):
        raise ValueError("Use a YAML list for training.subjects and training.save_steps.")
    items = value.split(",") if isinstance(value, str) else value
    return ",".join(str(item).strip() for item in items)


def optional_path(value):
    return Path(value).expanduser() if value else None


class Settings:
    """Load one experiment file. Resolve dependent paths after environment overrides."""

    def __init__(self, config=None, *, use_environment=None, independent=False):
        self.source = Path(config or ROOT / "mind3d_pp.yaml").expanduser().resolve()
        if not self.source.is_file():
            raise FileNotFoundError(f"Missing experiment YAML: {self.source}")
        cfg = OmegaConf.load(self.source)
        if not OmegaConf.is_dict(cfg) or "paths" not in cfg:
            raise ValueError(f"{self.source} needs the full fMRI-Prism YAML including paths")
        # The standalone path ignores unused PRISM stage/weight settings even when
        # an older experiment references a missing environment variable or a deleted file.
        template = ROOT / "mind3d_pp.yaml"
        if independent:
            plain = OmegaConf.to_container(cfg, resolve=False)
            # Only take the fitted mask location from older ROI YAMLs, never a stage.
            old_training = plain.pop("training", None) or {}
            g = plain.setdefault("g33", {})
            if not (g.get("roi_masks") or g.get("atlas_dir")) and old_training.get("roi_masks"):
                g["roi_masks"] = old_training["roi_masks"]
            plain["paths"].pop("checkpoint", None)
            legacy = plain.get("v4", {})
            if legacy.get("subjects") == "${training.subjects}":
                legacy.pop("subjects")
            if legacy.get("out") in ("${paths.outputs}/g33_v4_a12", "${paths.outputs}/g33_v4_a12_independent"):
                legacy.pop("out")
            cfg = OmegaConf.create(plain)
        if independent or self.source != template.resolve():
            defaults = OmegaConf.load(template)
            if not independent and "training" in cfg:
                # Preserve older full experiments' opt-in evaluation defaults.
                defaults = {k: defaults[k] for k in ("a11", "a12", "g33", "v4")}
            cfg = OmegaConf.merge(defaults, cfg)
        if independent:
            cfg.paths.checkpoint = None
        # Preserve existing v3 YAML files and the original TRELLIS target path.
        cfg.preprocessing.setdefault("dino_backend", "trellis")
        if cfg.preprocessing.dino_backend not in ("trellis", "dinov2"):
            raise ValueError("preprocessing.dino_backend must be trellis or dinov2.")
        # YAML is authoritative unless legacy shell overrides are explicitly enabled.
        if use_environment is not None:
            cfg.use_environment = use_environment
        if cfg.use_environment:
            if os.getenv("ENC") or os.getenv("ENC_DIR"):
                cfg.paths.encoder = cfg.paths.encoders = None
            for env, key in ENV_KEYS.items():
                if independent and (env == "CKPT" or key.startswith("training.")):
                    continue
                value = os.getenv(env)
                if value:
                    OmegaConf.update(cfg, key, value)
        if not independent:
            # Migrate only the former built-in default. Explicit --ckpt still wins.
            old_default = Path(cfg.paths.outputs).expanduser() / "p10" / "model_final.pt"
            if not (cfg.use_environment and os.getenv("CKPT")) and cfg.paths.checkpoint:
                if Path(cfg.paths.checkpoint).expanduser() == old_default:
                    cfg.paths.checkpoint = "${paths.outputs}/s3/model_final.pt"
            cfg.training.stages.pop("p10", None)
            old_init = cfg.training.stages.get("a19", {}).get("init_from")
            if old_init and Path(old_init).expanduser() == old_default:
                cfg.training.stages.a19.init_from = None
        self.config = cfg
        if (
            not isinstance(cfg.inference.subject, str)
            or not is_component(cfg.inference.subject)
            or "," in cfg.inference.subject
        ):
            raise ValueError("inference.subject must be one subject folder name.")
        paths = cfg.paths
        paths.workspace = str(Path(paths.workspace).expanduser())
        inf = cfg.inference
        if inf.perceptive not in ("keep", "mean") or inf.split not in ("test", "train"):
            raise ValueError("Expected inference.perceptive keep/mean and split test/train.")
        if inf.fmri_sub and not is_component(inf.fmri_sub):
            raise ValueError("inference.fmri_sub must be a single subject directory name.")
        if paths.prediction is None:
            name = subject_folder(inf.subject, inf.fmri_sub, inf.perceptive, inf.film_off)
            paths.prediction = str(Path(paths.run).expanduser() / name)
        for key in ("data", "targets", "outputs", "luma", "run", "prediction"):
            if not isinstance(paths[key], str) or not paths[key].strip():
                raise ValueError(f"paths.{key} must be a nonempty path.")
        self.data = Path(paths.data).expanduser()
        self.targets = Path(paths.targets).expanduser()
        self.outputs = Path(paths.outputs).expanduser()
        self.luma = Path(paths.luma).expanduser()
        self.names = Path(paths.names).expanduser() if paths.names else None
        self.checkpoint = optional_path(paths.checkpoint)
        self.run = Path(paths.run).expanduser()
        self.prediction = Path(paths.prediction).expanduser()
        self.meshes = Path(paths.meshes).expanduser()
        self.rendered = Path(paths.rendered).expanduser()
        self.encoder = os.path.expanduser(paths.encoder) if paths.encoder else None
        self.encoders = os.path.expanduser(paths.encoders) if paths.encoders else None
        self.subject = cfg.inference.subject
        self.subjects = csv_option(cfg.training.subjects)
        self.batch_size = cfg.training.batch_size
        self.image_model = os.path.expanduser(cfg.trellis.image_model)
        self.text_model = os.path.expanduser(cfg.trellis.text_model)
        self.trellis_python = os.path.expanduser(cfg.trellis.python) if cfg.trellis.python else None


def use_encoder(args, cfg):
    """Prefer the explicit CLI pair, then environment overrides, then YAML."""
    if args.enc_path or args.enc_dir:
        return
    if cfg.encoder and cfg.encoders:
        raise ValueError("Choose paths.encoder (ENC) or paths.encoders (ENC_DIR).")
    args.enc_dir = cfg.encoders
    args.enc_path = cfg.encoder
    if not (args.enc_path or args.enc_dir) and args.command != "predict":
        if not cfg.config.paths.default_encoder:
            raise ValueError("Set paths.encoder, paths.encoders or paths.default_encoder.")
        args.enc_path = os.path.expanduser(cfg.config.paths.default_encoder)


def train_settings(args, cfg):
    use_encoder(args, cfg)
    command = args.command
    if command != "train" and args.stage and command != args.stage:
        raise ValueError("Conflicting stage arguments.")
    args.stage = args.stage or ("s3" if command == "train" else command)
    if args.infer_out is not None:
        if not args.infer_after:
            raise ValueError("--infer-out requires --infer-after")
        args.infer_out = args.infer_out.expanduser()
    if args.infer_after and args.stage != "s3":
        raise ValueError("--infer-after is only available for s3")
    previous = STAGES[args.stage]
    stage = cfg.config.training.stages[args.stage]
    stage_dir = cfg.outputs / args.stage
    if args.rebuild_bank is not None:
        if args.stage != "s3" or args.init_from:
            raise ValueError("--rebuild-bank is only for an existing S-3 checkpoint")
        args.rebuild_bank = args.rebuild_bank.expanduser()
        args.resume = False
        stage_dir = stage_dir / "rebuilt"
    if args.resume_from is not None:
        args.resume_from = args.resume_from.expanduser()
        args.resume = True
        # Fork an older checkpoint without overwriting later files in the original run.
        stage_dir = stage_dir / f"from_{args.resume_from.stem}"
    args.out_dir = args.out_dir or stage_dir
    # Each stage can resume its own latest state, or start from a different checkpoint.
    if args.resume is None:
        args.resume = bool(stage.get("resume", False)) if not args.init_from else False
    if not (args.init_from or args.resume or args.rebuild_bank):
        args.init_from = optional_path(stage.get("init_from"))
    if previous and not (args.init_from or args.resume):
        args.init_from = cfg.outputs / previous / "model_final.pt"
    if args.max_step is None:
        args.max_step = stage.max_step
    if args.val_every is None:
        args.val_every = stage.val_every
    if args.save_every is None:
        args.save_every = stage.save_every
    if args.resume and args.init_from:
        raise ValueError("Choose --resume/--resume-from or --init_from.")
    if args.init_from and previous is None:
        raise ValueError("Omit --init_from when starting s3.")
    subs = args.subs.split(",")
    if any(not is_component(s) for s in subs) or len(set(subs)) != len(subs):
        raise ValueError("Provide distinct subject folder names.")
    if args.bs is None:
        args.bs = 2 * len(subs)
    if args.bs < 2 or args.bs % len(subs):
        raise ValueError("--bs must be at least two and divisible by the number of subjects")
    if type(args.bank_log_every) is not int or args.bank_log_every < 1:
        raise ValueError("training.bank_log_every / --bank-log-every must be a positive integer")
    if (
        min(args.workers, args.val_every) < 0
        or min(args.max_step, args.print_every, args.save_every, args.warmup, args.bank_c) < 1
    ):
        raise ValueError("Invalid worker count, interval, step count or bank dimension")
    if args.roi_masks is not None:
        args.roi_masks = args.roi_masks.expanduser()
        args.lam_subj = 0.0  # No separate subject classifier in ROI mode.
        if args.bank_c < 3:
            raise ValueError("ROI mode requires bank_c >= 3")
    if not 0 <= args.bank_lam <= 1:
        raise ValueError("--bank_lam must be between zero and one")


def infer_settings(args, cfg, *, check_files=True):
    from inference import prediction_folder

    use_encoder(args, cfg)
    if args.command == "predict" and args.fmri_sub and not args.subs:
        args.subs = cfg.subject
    if args.command == "infer":
        if args.subs is None:
            args.subs = cfg.subject
        if args.names is None and cfg.names:
            args.names = cfg.names
    # Only one branch uses the configured output. Explicit CLI changes stay isolated.
    args.prediction_dir = None
    if (
        args.command == "infer"
        and args.out is None
        and args.subs == cfg.subject
        and args.perceptive == cfg.config.inference.perceptive
        and args.fmri_sub == cfg.config.inference.fmri_sub
        and args.film_off == int(cfg.config.inference.film_off)
    ):
        args.prediction_dir = cfg.prediction
    args.out = args.out or cfg.run
    if args.subs is not None:
        subjects = args.subs.split(",")
        if len(set(subjects)) != len(subjects) or any(not is_component(s) for s in subjects):
            raise ValueError("Select distinct trained subject names.")
    if args.bs < 1:
        raise ValueError("--bs must be positive")
    if args.fmri_sub and not is_component(args.fmri_sub):
        raise ValueError("--fmri_sub must be a subject directory name")
    if args.fmri_sub and (not args.subs or "," in args.subs):
        raise ValueError("--fmri_sub requires one trained subject in --subs")
    if not check_files:
        return
    if not args.ckpt or not args.ckpt.is_file():
        raise FileNotFoundError(
            f"Missing PRISM checkpoint {args.ckpt}. Set paths.checkpoint or --ckpt."
        )
    if args.command == "infer":
        for branch in args.subs.split(","):
            dest = prediction_folder(args, branch)
            if dest.exists():
                raise FileExistsError(
                    f"{dest} exists. Choose a new paths.run, paths.prediction or --out."
                )


def trellis_settings(args, cfg, *, check_files=True):
    if args.limit < 0:
        raise ValueError("--limit must be non-negative")
    if args.command == "gen":
        if not 0 <= args.simplify <= 1 or args.texture_size < 1:
            raise ValueError("Expected simplify in [0,1] and a positive texture_size.")
        if args.subject_dir and args.pred:
            raise ValueError("Choose --subject-dir or --pred.")
        # With an explicit --pred directory, retain the original token-only mode.
        if args.pred is None:
            folder = args.subject_dir or cfg.prediction
            args.pred = folder / "tokens"
            args.out = args.out or (folder / "meshes" if args.subject_dir else cfg.meshes)
            args.slat_text = args.slat_text or folder / "prompt_text.json"
            if not (args.slat_steer or args.steer_runs):
                args.slat_steer = folder / "steer.json"
        if not args.out:
            raise ValueError("Supply --out with --pred.")
        if (args.slat_steer or args.steer_runs) and not args.slat_text:
            raise ValueError("Text steering requires --slat_text")
        if args.txt_ft and not args.slat_text:
            raise ValueError("--txt_ft requires text-conditioned SLat (--slat_text).")
        if args.seed < 0 or (args.app_seed is not None and args.app_seed < 0):
            raise ValueError("Generation seeds must be nonnegative.")
        if args.coords_dir and args.app_seed is None:
            raise ValueError("--coords-dir requires --app_seed.")
        for path in (args.slat_text, args.slat_steer, args.steer_runs, args.txt_ft, args.ss_ft):
            if check_files and path and not path.is_file():
                raise FileNotFoundError(path)
    if args.command == "yawsel" and args.nview < 1:
        raise ValueError("--nview must be positive")


# endregion


# region CLI arguments


def input_options(parser, cfg):
    parser.add_argument("--data_root", type=Path, default=cfg.data, help="fMRI-Shape root")
    parser.add_argument(
        "--repo",
        type=Path,
        default=cfg.source,
        help="Override encoder settings from another project or YAML",
    )
    parser.add_argument(
        "--device", default=cfg.config.device, help="Auto-select CUDA or CPU when unset"
    )
    enc = parser.add_mutually_exclusive_group()
    enc.add_argument("--enc_path", help="Shared frozen encoder checkpoint")
    enc.add_argument("--enc_dir", help="Directory with subNN_encoder.pt files")


def training_options(p, cfg):
    train = cfg.config.training
    input_options(p, cfg)
    p.add_argument(
        "--tgt", type=Path, default=cfg.targets, help="Root containing dino/ and appearance targets"
    )
    p.add_argument("--out_dir", type=Path)
    p.add_argument("--stage", choices=list(STAGES), default=None)
    p.add_argument("--infer-after", action="store_true",
                   help="Run infer after S-3 successfully saves its rebuilt Bank.")
    p.add_argument("--infer-out", type=Path,
                   help="Optional inference output root for --infer-after.")
    p.add_argument("--init_from", type=Path, help="Previous stage model_final.pt for fine-tuning")
    resume = p.add_mutually_exclusive_group()
    resume.add_argument(
        "--rebuild-bank", type=Path, nargs="?", const=cfg.outputs / "s3" / "model_final.pt",
        metavar="S3_CHECKPOINT",
        help="Rebuild the Bank only. Default source s3/model_final.pt, output s3/rebuilt/.",
    )
    resume.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Continue from model_latest.pt in --out_dir",
    )
    resume.add_argument(
        "--resume-from", "--resume_from", type=Path, metavar="CHECKPOINT",
        help="Restore a full same-stage checkpoint. Defaults to a new from_<name> subdirectory.",
    )
    p.add_argument("--subs", default=cfg.subjects)
    p.add_argument(
        "--bs",
        type=int,
        default=cfg.batch_size,
        help="Batch size, default two examples per subject",
    )
    p.add_argument("--workers", type=int, default=train.workers)
    p.add_argument("--max_step", type=int)
    p.add_argument("--lr", type=float, default=cfg.config.learning_rate)
    p.add_argument("--warmup", type=int, default=train.warmup)
    p.add_argument("--wd", type=float, default=train.wd)
    p.add_argument("--seed", type=int, default=train.seed)
    p.add_argument("--roi-masks", type=Path, default=optional_path(train.get("roi_masks")),
                   help="Directory of fitted ROI masks. Enables the ROI-first model.")
    p.set_defaults(roi_decoder_dim=train.get("roi_decoder_dim", 768),
                   roi_queries=train.get("roi_queries", 1374))
    p.add_argument("--bank_c", type=int, default=train.bank_c)
    p.add_argument("--bank_lam", type=float, default=train.bank_lam)
    p.add_argument("--lam_tok", type=float, default=train.lam_tok)
    p.add_argument("--lam_proto", type=float, default=train.lam_proto)
    p.add_argument("--lam_subj", type=float, default=train.lam_subj)
    p.add_argument("--lam_app", type=float, default=train.lam_app)
    p.add_argument(
        "--lam_bri", type=float, default=train.lam_bri, help="A-19 brightness loss coefficient"
    )
    p.add_argument(
        "--app_tgt",
        type=Path,
        default=optional_path(train.app_tgt),
        help="Default <tgt>/app_target.npz",
    )
    p.add_argument(
        "--bri_tgt",
        type=Path,
        default=optional_path(train.bri_tgt),
        help="A-19 only, default <tgt>/bri_target.npz",
    )
    p.add_argument("--print_every", type=int, default=train.print_every)
    p.add_argument(
        "--bank-log-every", "--bank_log_every", type=int, default=train.get("bank_log_every", 1),
        help="Bank progress interval in batches. Always show the first and last batch per subject.",
    )
    p.add_argument(
        "--val_every", type=int, help="Interval to report test metrics, 0 disables reporting"
    )
    p.add_argument("--save_every", type=int, help="Checkpoint interval. S-3 keeps each step file.")
    p.add_argument(
        "--save_steps",
        default=csv_option(train.save_steps),
        help="Comma-separated extra snapshot steps. S-3 includes optimizer and scheduler state.",
    )


def inference_options(parser, cfg):
    input_options(parser, cfg)
    inf = cfg.config.inference
    parser.add_argument("--ckpt", type=Path, default=cfg.checkpoint)
    parser.add_argument("--out", type=Path, help="Override the inference output root")
    parser.add_argument(
        "--subs", help="Trained subjects. infer uses inference.subject, predict defaults to all"
    )
    parser.add_argument("--split", default=inf.split, choices=["train", "test"])
    parser.add_argument("--bs", type=int, default=cfg.config.inference.batch_size)
    parser.add_argument(
        "--list",
        type=Path,
        default=optional_path(inf.list_file),
        help="Override the split list with synset/uid lines",
    )
    parser.add_argument("--names", type=Path, help="Restrict prediction to these object UIDs")
    parser.add_argument(
        "--fmri_sub",
        default=inf.fmri_sub,
        help="Read this subject with a trained --subs branch for transfer",
    )
    parser.add_argument("--perceptive", default=inf.perceptive, choices=["keep", "mean"])
    parser.add_argument("--film_off", type=int, choices=[0, 1], default=int(inf.film_off))
    parser.add_argument("--save_tokens", type=int, choices=[0, 1], default=int(inf.save_tokens))
    parser.add_argument("--detail_scale", type=float, default=inf.detail_scale)


def prompt_options(parser, cfg):
    parser.add_argument("--comp", type=Path, required=True, help="Inference components.npz")
    parser.add_argument("--out", type=Path, required=True, help="Prompt JSON for --slat_text")
    parser.add_argument("--steer", type=Path, help="Detail JSON for --slat_steer")
    parser.add_argument("--runs", type=Path, help="Detail and brightness JSON for --steer_runs")
    parser.add_argument("--tag", default="appearance", help="Output subdirectory for --steer_runs")
    parser.add_argument(
        "--k", type=float, default=cfg.config.inference.detail_scale, help="Detail scale"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--beta", type=float, help="Fixed brightness strength, e.g. 0.6")
    group.add_argument(
        "--calibration",
        type=Path,
        nargs=2,
        metavar=("TARGET", "CURVE"),
        help="Brightness target statistics and beta-to-L* curve JSONs",
    )


def trellis_repo_option(p, cfg):
    repo = cfg.config.trellis.repo
    p.add_argument("--trellis_repo", type=Path, default=Path(repo).expanduser() if repo else None)


def image_options(p, cfg):
    trellis_repo_option(p, cfg)
    p.add_argument("--model", default=cfg.image_model, help="TRELLIS image model path or Hub ID")
    p.add_argument("--limit", type=int, default=0, help="Maximum number of objects (0 = all)")


def dino_options(p, cfg):
    image_options(p, cfg)
    p.set_defaults(limit=cfg.config.preprocessing.dino_limit)
    p.add_argument(
        "--dino-backend",
        "--dino_backend",
        choices=("trellis", "dinov2"),
        default=cfg.config.preprocessing.dino_backend,
        help="trellis uses the original pipeline, dinov2 extracts ViT-L/14-reg targets directly",
    )
    p.add_argument("--device", default=cfg.config.device, help="Device for standalone dinov2")
    p.add_argument("--view", type=int, default=cfg.config.preprocessing.view)
    p.add_argument(
        "--thr",
        type=int,
        default=cfg.config.preprocessing.thr,
        help="Foreground if min(R, G, B) < thr",
    )


def generation_options(gen, cfg):
    image_options(gen, cfg)
    tr = cfg.config.trellis
    gen.set_defaults(limit=tr.limit)
    gen.add_argument("--out", type=Path)
    gen.add_argument(
        "--subject-dir", type=Path, help="Use tokens and prompts from this inference folder"
    )
    gen.add_argument("--pred", type=Path, help="Directory of <uid>.npy token files")
    gen.add_argument(
        "--gen_names",
        type=Path,
        default=optional_path(tr.gen_names),
        help="Restrict generation to these UIDs, one per line",
    )
    gen.add_argument("--seed", type=int, default=cfg.config.trellis.seed)
    ft = gen.add_mutually_exclusive_group()
    ft.add_argument(
        "--txt_ft",
        "--txt-ft",
        type=Path,
        default=optional_path(tr.get("txt_ft")),
        help="Merged A11 Q/KV checkpoint, e.g. ft_best.pt",
    )
    ft.add_argument("--no-txt-ft", dest="txt_ft", action="store_const", const=None)
    appearance = gen.add_mutually_exclusive_group()
    appearance.add_argument("--app_seed", "--app-seed", type=int, default=tr.get("app_seed"))
    appearance.add_argument("--no-app-seed", dest="app_seed", action="store_const", const=None)
    gen.add_argument(
        "--coords-dir", type=Path, help="Shared sparse coordinates for fixed structure"
    )
    gen.add_argument(
        "--ss_ft",
        type=Path,
        default=optional_path(tr.ss_ft),
        help="Optional sparse structure flow state dict",
    )
    gen.add_argument(
        "--save_occ",
        type=int,
        choices=[0, 1],
        default=int(tr.save_occ),
        help="Save packed 64³ occupancy",
    )
    gen.add_argument(
        "--slat_text", type=Path, help="Use text for appearance, with a UID-to-prompt JSON"
    )
    gen.add_argument("--text_model", default=cfg.text_model)
    steer = gen.add_mutually_exclusive_group()
    steer.add_argument(
        "--slat_steer", type=Path, help="JSON mapping UIDs to text steering parameters"
    )
    steer.add_argument(
        "--steer_runs", type=Path, help="JSON mapping run tags to UID steering tables"
    )
    gen.add_argument(
        "--snap",
        default=csv_option(tr.snap) or None,
        help="Comma-separated yaw angles in degrees for Gaussian renders",
    )
    gen.add_argument("--simplify", type=float, default=tr.simplify)
    gen.add_argument("--texture_size", type=int, default=tr.texture_size)
    gen.add_argument("--snap_el", type=float, default=tr.snap_el)
    gen.add_argument("--snap_r", type=float, default=tr.snap_r)
    gen.add_argument("--snap_fov", type=float, default=tr.snap_fov)


def render_options(parser, cfg):
    render = cfg.config.rendering
    parser.add_argument("--gpu", type=int, default=cfg.config.evaluation.get("gpu", 0))
    parser.add_argument("--glb", type=Path, default=cfg.meshes)
    parser.add_argument("--out", type=Path, default=cfg.rendered)
    parser.add_argument("--res", type=int, default=render.res)
    parser.add_argument("--views", type=int, default=render.views)
    parser.add_argument("--elev", type=float, default=render.elev)


def yaw_options(parser, cfg):
    parser.add_argument("--glb", type=Path, default=cfg.meshes)
    parser.add_argument("--sel", type=Path, default=cfg.prediction / "yaw/yawsel.json")
    parser.add_argument("--out", type=Path, default=cfg.prediction / "aligned")


def score_options(parser, cfg):
    ev = cfg.config.evaluation
    parser.add_argument(
        "--all-metrics",
        "--all",
        action=argparse.BooleanOptionalAction,
        help="표의 8개 지표 전체 평가. 기존 YAML은 --mesh --image 함께 사용 시 자동 적용",
    )
    parser.add_argument(
        "--method", default=ev.get("method"), help="결과표의 Methods 열에 표시할 이름"
    )
    parser.add_argument(
        "--log-every",
        "--log_every",
        type=int,
        default=ev.get("log_every", 1),
        help="평가 진행 로그 간격 (객체 수). 기본 1, 0은 로그 끄기",
    )
    parser.add_argument("--components", type=Path, default=cfg.prediction / "components.npz")
    parser.add_argument("--mesh", action=argparse.BooleanOptionalAction, default=ev.mesh)
    parser.add_argument("--image", action=argparse.BooleanOptionalAction, default=ev.image)
    parser.add_argument("--pred_mesh", type=Path)
    parser.add_argument("--gt_mesh", type=Path)
    parser.add_argument("--samples", type=int, default=ev.samples)
    parser.add_argument(
        "--fpd_checkpoint",
        "--fpd-checkpoint",
        type=Path,
        default=optional_path(ev.fpd_checkpoint),
        help="TreeGAN PointNet 경로. 전체 평가에서 생략하면 자동 다운로드",
    )
    parser.add_argument("--pred_views", type=Path)
    parser.add_argument("--gt_views", type=Path)
    parser.add_argument("--views", type=int, default=cfg.config.rendering.views)
    parser.add_argument("--lpips", action=argparse.BooleanOptionalAction, default=ev.lpips)
    parser.add_argument("--nway", action=argparse.BooleanOptionalAction, default=ev.nway)
    parser.add_argument("--trials", type=int, default=ev.trials)
    parser.add_argument("--seed", type=int, default=ev.seed)
    parser.add_argument("--device", default=ev.device, help="Device for learned metrics")
    parser.add_argument("--gpu", type=int, help="Select one visible CUDA GPU for learned metrics")
    parser.add_argument(
        "--color", action=argparse.BooleanOptionalAction, default=ev.get("color", False)
    )
    parser.add_argument("--color-bins", type=int, default=ev.get("color_bins", 16))
    parser.add_argument(
        "--appearance-views",
        type=Path,
        nargs="+",
        help="Rendered folders for different appearance seeds at fixed structure",
    )
    parser.add_argument("--output", type=Path, help="Also save a JSON score report")
    parser.add_argument("--uid-list", type=Path, help="Score these UIDs only")
    parser.add_argument(
        "--check-files",
        action="store_true",
        help="Check all requested inputs and show missing files without computing metrics",
    )
    a12 = cfg.config.get("a12", {})
    parser.add_argument("--alpha-threshold", type=int, default=a12.get("alpha_threshold", 127))
    parser.add_argument(
        "--stimulus-threshold", type=int, default=a12.get("stimulus_threshold", 235)
    )


def score_settings(args, cfg, argv=()):
    ev = cfg.config.evaluation
    disabled = {"--no-mesh", "--no-image", "--no-nway", "--no-lpips"}.intersection(argv)
    if args.all_metrics and disabled:
        raise ValueError("--all-metrics cannot be combined with " + ", ".join(sorted(disabled)))
    if args.all_metrics is None:
        full = ev.get("all_metrics")
        if full is not None and type(full) is not bool:
            raise ValueError("evaluation.all_metrics must be true, false or null.")
        if full is None:
            full = args.mesh and args.image
        args.all_metrics = bool(full and not disabled)
    if args.all_metrics:
        args.mesh = args.image = args.lpips = args.nway = True
    if "--no-mesh" in argv and not (args.pred_mesh or args.gt_mesh):
        args.fpd_checkpoint = None
    if "--no-image" in argv and not (args.pred_views or args.gt_views):
        args.lpips = args.nway = False
    args.auto_fpd = args.all_metrics and not args.fpd_checkpoint
    args.method = args.method or args.components.resolve().parent.name or "Ours"
    args.csv = None
    if args.all_metrics and not args.check_files:
        args.output = args.output or args.components.parent / "scores.json"
        args.csv = args.output.with_suffix(".csv")
        if args.csv == args.output:
            raise ValueError("Use --output with a JSON filename. The CSV is saved alongside it.")
    if args.output and args.output.resolve() == args.components.resolve():
        raise ValueError("The score report cannot overwrite components.npz.")
    if args.check_files and not (
        args.mesh
        or args.image
        or args.color
        or args.pred_views
        or args.gt_views
        or args.lpips
        or args.nway
        or args.appearance_views
    ):
        args.mesh = True
    if args.appearance_views:
        args.color = True
        if (
            len(set(args.appearance_views)) != len(args.appearance_views)
            or len(args.appearance_views) < 2
        ):
            raise ValueError("Select at least two distinct --appearance-views folders.")
    if args.mesh or args.pred_mesh or args.gt_mesh or args.fpd_checkpoint:
        args.pred_mesh = args.pred_mesh or cfg.meshes
        args.gt_mesh = args.gt_mesh or optional_path(cfg.config.paths.gt_mesh)
    if args.image or args.pred_views or args.gt_views or args.lpips or args.nway or args.color:
        args.pred_views = args.pred_views or cfg.rendered
        args.gt_views = args.gt_views or optional_path(cfg.config.paths.gt_views)


def experiment_options(command, cfg):
    a, b = cfg.config.get("a11", {}), cfg.config.get("a12", {})
    prep = command("a11-prep", "ShapeNet 정답 메시에서 누락된 A11 SLat 생성")
    image_options(prep, cfg)
    opt = a.get("prep", {})
    prep.set_defaults(data_root=cfg.data, limit=opt.get("limit", 0))
    prep.add_argument("--gt-mesh", type=Path, default=optional_path(cfg.config.paths.gt_mesh))
    prep.add_argument("--uid", help="One UID within the selected training and validation lists")
    prep.add_argument(
        "--check-files",
        dest="check_data",
        action="store_true",
        help="Only check existing SLat files and required GT meshes on CPU",
    )
    prep.add_argument("--blender", default=opt.get("blender", "blender"))
    prep.add_argument(
        "--slat-encoder",
        default=opt.get("slat_encoder"),
        help="Local or Hub checkpoint prefix without extension",
    )
    for key, default in (("views", 150), ("resolution", 512), ("batch_size", 8), ("samples", 128)):
        prep.add_argument("--" + key.replace("_", "-"), type=int, default=opt.get(key, default))
    lora = command("a11-train", "TRELLIS 텍스트 SLat의 Q·V LoRA 학습")
    trellis_repo_option(lora, cfg)
    lora.set_defaults(model=cfg.image_model, text_model=cfg.text_model, data_root=cfg.data)
    checks = lora.add_mutually_exclusive_group()
    checks.add_argument(
        "--check", action="store_true", help="Verify initial LoRA and paired losses only"
    )
    checks.add_argument(
        "--check-data", action="store_true", help="CPU-only split and SLat file checks"
    )
    for sub in (prep, lora):
        for key in ("latents", "annotation", "train_list", "val_list"):
            sub.add_argument(
                "--" + key.replace("_", "-"), type=Path, default=optional_path(a.get(key))
            )
        sub.add_argument("--seed", type=int, default=a.get("seed", 1))
        sub.add_argument("--val-fraction", type=float, default=a.get("val_fraction", 0.1))
    lora.add_argument("--out", type=Path, default=optional_path(a.get("out")))
    for key in ("rank", "batch_size", "accum", "steps", "val_every"):
        lora.add_argument("--" + key.replace("_", "-"), type=int, default=a.get(key))
    for key in ("alpha", "learning_rate", "ema", "p_drop_txt"):
        lora.add_argument(
            "--" + key.replace("_", "-"),
            type=float,
            default=a.get(key),
        )
    lora.add_argument(
        "--grad-ckpt", action=argparse.BooleanOptionalAction, default=a.get("grad_ckpt", True)
    )

    exp = command("a11-run", "A/B/C 비교 실험 및 외형 시드별 생성·평가")
    exp.add_argument(
        "--variants", nargs="+", choices=("A", "B", "C"), default=list(a.get("variants", []))
    )
    exp.add_argument("--weights", type=Path, default=optional_path(a.get("weights")))
    exp.add_argument(
        "--app-seeds",
        type=int,
        nargs="*",
        default=list(a.get("app_seeds", [])),
        help="Leave empty to omit additional fixed-structure runs",
    )
    exp.add_argument(
        "--structure-seed", type=int, default=a.get("structure_seed", cfg.config.trellis.seed)
    )
    exp.add_argument("--beta", type=float, default=a.get("beta"))
    exp.add_argument("--limit", type=int, default=cfg.config.trellis.limit)
    exp.add_argument("--uid-list", type=Path, default=optional_path(cfg.config.trellis.gen_names))

    fix = command("a12", "GLB 밝기 보정, 재렌더링 및 전후 비교")
    fix.add_argument(
        "--status", action="store_true", help="Report completed outputs without rendering"
    )
    fix.add_argument(
        "--glb", type=Path, help="One existing <uid>/<uid>.glb tree, overriding A11 source"
    )
    fix.add_argument(
        "--source-variant", choices=("A", "B", "C"), default=b.get("source_variant", "C")
    )
    for key, kind in (
        ("iterations", int),
        ("k_max", float),
        ("percentile", float),
        ("view", int),
        ("alpha_threshold", int),
        ("stimulus_threshold", int),
    ):
        fix.add_argument("--" + key.replace("_", "-"), type=kind, default=b.get(key))
    for p, block, gpu in (
        (exp, a, cfg.config.evaluation.get("gpu", 0)),
        (fix, b, b.get("eval_gpu", 1)),
    ):
        p.add_argument("--out", type=Path, default=optional_path(block.get("results")))
        p.add_argument(
            "--seeds", type=int, nargs="+", default=list(block.get("seeds", a.get("seeds", [])))
        )
        p.add_argument("--gpu", type=int, default=gpu, help="Render and CUDA score GPU")
        p.add_argument(
            "--evaluate", action=argparse.BooleanOptionalAction, default=block.get("evaluate", True)
        )


def experiment_settings(args, cfg):
    if "a11" not in cfg.config or (args.command == "a12" and "a12" not in cfg.config):
        raise ValueError("Merge the a11/a12 sections of mind3d_pp.yaml from Flat v4.")
    if args.command == "a11-prep":
        if not args.latents or not args.annotation or bool(args.train_list) != bool(args.val_list):
            raise ValueError("Set a11.latents and annotation. Supply both split files or neither.")
        if min(args.views, args.resolution, args.samples, args.batch_size) < 1 or args.limit < 0:
            raise ValueError(
                "A11 prep needs positive views, resolution, samples and batch size, and limit >= 0."
            )
        if not 0 <= args.seed < 2**32 or not 0 < args.val_fraction < 1:
            raise ValueError("Invalid A11 seed or validation fraction.")
        args.slat_encoder = os.path.expanduser(
            args.slat_encoder or f"{args.model.rstrip('/')}/ckpts/slat_enc_swin8_B_64l8_fp16"
        )
        return
    if not args.out:
        raise ValueError("An experiment output path is required.")
    if args.command == "a11-train":
        if not args.latents or not args.annotation or bool(args.train_list) != bool(args.val_list):
            raise ValueError("Set a11.latents and annotation. Supply both split files or neither.")
        positive = [
            args.batch_size,
            args.rank,
            args.accum,
            args.steps,
            args.val_every,
            args.alpha,
            args.learning_rate,
        ]
        if (
            not all(x is not None and math.isfinite(x) and x > 0 for x in positive)
            or None in (args.seed, args.ema, args.p_drop_txt, args.val_fraction)
            or not 0 <= args.seed < 2**32
            or not 0 <= args.ema < 1
            or not 0 <= args.p_drop_txt <= 1
            or not 0 < args.val_fraction < 1
        ):
            raise ValueError("Invalid A11 training parameters.")
        return
    if (
        args.gpu < 0
        or not args.seeds
        or len(set(args.seeds)) != len(args.seeds)
        or any(type(seed) is not int or seed < 0 for seed in args.seeds)
    ):
        raise ValueError("Use a nonnegative GPU and distinct nonnegative seeds.")
    args.components = cfg.prediction / "components.npz"
    args.frames = optional_path(cfg.config.paths.gt_views)
    if args.command == "a11-run":
        if (
            args.beta is None
            or not args.variants
            or not set(args.variants) <= {"A", "B", "C"}
            or len(set(args.variants)) != len(args.variants)
            or args.limit < 0
            or not math.isfinite(args.beta)
            or args.structure_seed < 0
            or len(set(args.app_seeds)) != len(args.app_seeds)
            or any(type(s) is not int or s < 0 for s in args.app_seeds)
        ):
            raise ValueError("Check variants, limit, steering strength and appearance seeds.")
        if set(args.variants) - {"A"} and args.weights is None:
            raise ValueError("B and C require a11.weights.")
        args.tokens = cfg.prediction / "tokens"
        args.detail_scale = cfg.config.inference.detail_scale
        args.generation_runs = len(args.variants) * (len(args.seeds) + len(args.app_seeds))
    else:
        if (
            None
            in (
                args.iterations,
                args.k_max,
                args.percentile,
                args.view,
                args.alpha_threshold,
                args.stimulus_threshold,
            )
            or args.source_variant not in ("A", "B", "C")
            or args.iterations < 1
            or not 0 < args.percentile <= 100
            or not 0 < args.k_max < math.inf
            or not 0 <= args.view < cfg.config.rendering.views
            or not 0 <= args.alpha_threshold < 255
            or not 0 < args.stimulus_threshold <= 255
        ):
            raise ValueError(
                "Invalid A12 variant, iteration count, percentile, gain, view or thresholds."
            )
        args.sources = (
            {"external": args.glb}
            if args.glb
            else {
                f"seed_{s}": optional_path(cfg.config.a11.results)
                / args.source_variant
                / f"seed_{s}"
                / "meshes"
                for s in args.seeds
            }
        )


def build_parser(cfg):
    parser = argparse.ArgumentParser(
        prog="prism.py",
        description="fMRI-Prism | 전처리 · 학습 · 추론 · 메시 생성 · 평가",
        epilog="예시  python prism.py prep --help   |   python prism.py s3 --max_step 2",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Full experiment YAML, default mind3d_pp.yaml",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Print resolved command settings without running the model",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name, help_text, aliases=()):
        return commands.add_parser(
            name, aliases=list(aliases), description=help_text, help=help_text, allow_abbrev=False
        )

    prep = command("prep", "프레임, 외형 및 DINO 목표 생성")
    dino_options(prep, cfg)
    prep.add_argument(
        "--skip-dino",
        "--skip_dino",
        action=argparse.BooleanOptionalAction,
        default=cfg.config.preprocessing.skip_dino,
        help="CPU 단계까지만 실행",
    )
    frames = command("frames", "영상 프레임과 질감 특징만 추출")
    frames.add_argument("--limit", type=int, default=0)
    frames.add_argument(
        "--eval_views", action="store_true", help="Save six matched evaluation views"
    )
    app = command("appearance", "학습 분할로 질감 PCA와 외형 목표 계산")
    bri = command("bri", "학습용 렌더링 밝기와 목표 통계 준비", ["brightness"])
    for sub in (prep, frames, app, bri):
        sub.add_argument("--data_root", type=Path, default=cfg.data)
    for sub in (prep, frames):
        sub.add_argument("--out", type=Path, default=cfg.targets)
        sub.add_argument("--workers", type=int, default=cfg.config.preprocessing.workers)
    app.add_argument("--features", type=Path, default=cfg.targets / "texture.npz")
    app.add_argument("--out", type=Path, default=cfg.targets / "app_target.npz")
    bri.add_argument("--frames", type=Path, default=cfg.targets / "frames")
    bri.add_argument("--render_luma", type=Path, default=cfg.luma)
    bri.add_argument("--out", type=Path, default=cfg.targets / "bri_target.npz")
    bri.add_argument("--stats", type=Path)
    training_options(command("train", "S-3 학습과 최종 Bank 재구성 또는 선택적 A-19 미세조정", STAGES), cfg)
    inference_options(
        command("infer", "추론과 프롬프트 생성. predict는 예측만 수행", ["predict"]), cfg
    )
    prompt_options(command("prompts", "예측 범주와 외형으로 프롬프트 및 보정 JSON 작성"), cfg)
    dino = command("dino", "저장된 뷰에서 DINO 목표만 추출")
    dino_options(dino, cfg)
    dino.add_argument("--uid-list", type=Path, help="Only extract the specified UIDs")
    dino.add_argument("--frames", type=Path, default=cfg.targets / "frames")
    dino.add_argument("--out", type=Path, default=cfg.targets / "dino")
    generation_options(command("gen", "예측 토큰과 외형 프롬프트로 GLB 생성"), cfg)
    generation_options(command("demo", "테스트 물체 한 개로 추론 및 GLB 생성"), cfg)
    render_options(command("render", "텍스처가 있는 GLB의 평가용 뷰 렌더링"), cfg)
    yaw = command("yawsel", "예측 토큰과 렌더링 뷰로 방위 선택")
    image_options(yaw, cfg)
    yaw.add_argument(
        "--pred", type=Path, default=cfg.prediction / "tokens", help="Predicted tokens"
    )
    yaw.add_argument(
        "--frames", type=Path, default=cfg.prediction / "yaw_views", help="Rendered views"
    )
    yaw.add_argument("--nview", type=int, default=cfg.config.rendering.yaw_views)
    yaw.add_argument("--out", type=Path, default=cfg.prediction / "yaw")
    yaw_options(command("yaw-apply", "선택한 방위를 GLB에 적용"), cfg)
    score_options(command("score", "범주, 메시 및 이미지 평가", ["evaluate"]), cfg)
    experiment_options(command, cfg)
    pipeline.add_commands(command, cfg, csv_option)
    command("show-config", "선택된 YAML 경로와 적용된 설정 확인")
    trellis_repo_option(
        command("check-trellis", "가중치를 불러오지 않고 TRELLIS 경로와 Python 환경 확인"), cfg
    )
    command("test", "데이터 없이 CPU 단위 테스트 실행")
    return parser


# endregion


# region Command dispatch and separate Python environment for TRELLIS


GPU_COMMANDS = {
    "dino",
    "gen",
    "yawsel",
    "render",
    "yaw-apply",
    "check-trellis",
    "a11-prep",
    "a11-train",
    "v4-encz",
    "v4",
}


def invoke(arguments, cfg, *, gpu=False, gpu_id=None):
    """Run an isolated phase and return its memory before the next phase."""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    python = sys.executable
    if gpu_id is not None:
        if gpu_id < 0:
            raise ValueError("GPU index must be nonnegative.")
        visible = env.get("CUDA_VISIBLE_DEVICES")
        devices = (
            [x.strip() for x in visible.split(",") if x.strip()] if visible is not None else None
        )
        if devices is not None and (gpu_id >= len(devices) or devices[gpu_id] == "-1"):
            raise ValueError(
                f"GPU index {gpu_id} unavailable within CUDA_VISIBLE_DEVICES={visible!r}"
            )
        env["CUDA_VISIBLE_DEVICES"] = devices[gpu_id] if devices is not None else str(gpu_id)
        env["PRISM_EVAL_WORKER"] = "1"
    if gpu:
        python = cfg.trellis_python or python
        env.pop("TPY", None)
        # The child reads the same YAML, which may itself specify a Python.
        env["PRISM_GPU_WORKER"] = "1"
    try:
        result = subprocess.run(
            [
                python,
                str(Path(__file__).resolve()),
                "--config",
                str(cfg.source),
                *map(str, arguments),
            ],
            env=env,
            check=False,
        )
    except (FileNotFoundError, PermissionError) as exc:
        raise ValueError(f"Cannot run {python}. Check trellis.python in {cfg.source}.") from exc
    if result.returncode:
        raise SystemExit(result.returncode)


def demo(cfg, gen_options):
    """Choose one available test object and keep the rest of the run unchanged."""
    if not cfg.checkpoint or not cfg.checkpoint.is_file():
        raise FileNotFoundError(cfg.checkpoint)
    sample = next(
        (
            k
            for k in read_keys(cfg.data, "test")
            if (
                cfg.data / (cfg.config.inference.fmri_sub or cfg.subject) / "npy_data" / f"{k}.npy"
            ).is_file()
        ),
        None,
    )
    if sample is None:
        raise ValueError(f"No test object has an fMRI array for {cfg.subject}.")
    cfg.outputs.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="demo.", dir=cfg.outputs))
    names = run / "one.txt"
    names.write_text(sample + "\n", encoding="utf-8")
    print(f"Demo {sample} in {run}", flush=True)
    invoke(["infer", "--names", names, "--out", run, "--bs", 1], cfg)
    inf = cfg.config.inference
    folder = run / subject_folder(cfg.subject, inf.fmri_sub, inf.perceptive, inf.film_off)
    invoke(["gen", "--subject-dir", folder, *gen_options], cfg, gpu=True)


# region A11 and A12 experiments


def render_job(args, cfg, meshes, output, views=None):
    cmd = ["render", "--glb", meshes, "--out", output, "--gpu", args.gpu]
    if views:
        cmd.extend(["--views", views])
    invoke(cmd, cfg, gpu=True, gpu_id=args.gpu)


def score_job(args, cfg, folder, meshes, uid_list, appearance=()):
    cmd = [
        "score",
        "--components",
        args.components,
        "--uid-list",
        uid_list,
        "--pred_views",
        folder / "render",
        "--gt_views",
        args.frames,
        "--output",
        folder / "scores.json",
        "--method",
        str(folder.relative_to(args.out)),
        "--color",
        "--image",
        "--gpu",
        args.gpu,
    ]
    ev = cfg.config.evaluation
    if ev.get("all_metrics") is not False:
        cmd.extend(["--all-metrics", "--pred_mesh", meshes])
    elif ev.mesh or ev.fpd_checkpoint:
        cmd.extend(["--pred_mesh", meshes])
    if len(appearance) > 1:
        cmd.extend(["--appearance-views", *appearance])
    if args.command == "a12":
        cmd.extend(
            [
                "--alpha-threshold",
                args.alpha_threshold,
                "--stimulus-threshold",
                args.stimulus_threshold,
            ]
        )
    invoke(cmd, cfg, gpu_id=args.gpu if str(ev.device).startswith("cuda") else None)
    return json.loads((folder / "scores.json").read_text(encoding="utf-8"))


def seed_summary(reports):
    """Keep per-seed results comparable. Exclude counts and per-class subreports."""
    import numpy as np

    values = {}
    for seed, report in reports.items():
        values[seed] = {
            key: value
            for key, value in {**report, **report.get("color", {})}.items()
            if key not in ("objects", "known_objects") and isinstance(value, (int, float))
        }
    columns = set.intersection(*(set(row) for row in values.values()))
    return {
        "seeds": values,
        "mean": {key: float(np.mean([r[key] for r in values.values()])) for key in sorted(columns)},
        "std": {key: float(np.std([r[key] for r in values.values()])) for key in sorted(columns)},
    }


def run_a11(args, cfg):
    """Generate A/B/C from the same predictions. Each gen runs in a fresh worker."""
    import numpy as np

    from inference import make_prompts

    with np.load(args.components, allow_pickle=False) as data:
        prompts, detail, full = make_prompts(data, steer=True, k=args.detail_scale, beta=args.beta)
    uids = preprocess.read_uids(args.uid_list) if args.uid_list else sorted(prompts)
    uids = uids[: args.limit or None]
    if not uids or any(not is_component(u) or u not in prompts for u in uids):
        raise ValueError("Every selected UID must have a predicted prompt and tokens.")
    tr = cfg.config.trellis
    ss = optional_path(tr.ss_ft)
    needs_ft = bool(set(args.variants) - {"A"})
    weights = fingerprint([args.weights]) if needs_ft else None
    if needs_ft and args.weights.name == "ft_best.pt":
        info = args.weights.with_name("best.json")
        if info.exists() and json.loads(info.read_text(encoding="utf-8")).get("step") == 0:
            print("Warning: step 0 was best. B/C use the initial text weights.", file=sys.stderr)
    shared = {
        "uids": uids,
        "components": fingerprint([args.components]),
        "tokens": fingerprint(args.tokens / f"{u}.npy" for u in uids),
        "image_model": cfg.image_model,
        "text_model": cfg.text_model,
        "ss_ft": fingerprint([ss]) if ss else None,
        "simplify": tr.simplify,
        "texture_size": tr.texture_size,
        "detail_scale": args.detail_scale,
        "rendering": OmegaConf.to_container(cfg.config.rendering, resolve=True),
    }
    root = args.out
    record_run(root, shared)
    names = root / "uids.txt"
    names.write_text("\n".join(uids) + "\n", encoding="utf-8")
    write_report(root / "prompt_text.json", {uid: prompts[uid] for uid in uids})
    comparison = {}
    table_rows = []
    for variant in args.variants:
        dst = root / variant
        reports = {}
        record_run(
            dst,
            {
                "txt_ft": weights if variant != "A" else None,
                "beta": None if variant == "C" else args.beta,
            },
        )
        steering = detail if variant == "C" else full
        write_report(dst / "steer.json", {uid: steering[uid] for uid in uids})
        jobs = [(s, None, dst / f"seed_{s}") for s in args.seeds]
        jobs += [
            (args.structure_seed, a, dst / f"structure_{args.structure_seed}" / f"app_{a}")
            for a in args.app_seeds
        ]
        for seed, app, folder in jobs:
            meshes = folder / "meshes"
            record_run(folder, {"variant": variant, "seed": seed, "app_seed": app})
            cmd = [
                "gen",
                "--pred",
                args.tokens,
                "--gen_names",
                names,
                "--limit",
                0,
                "--slat_text",
                root / "prompt_text.json",
                "--slat_steer",
                dst / "steer.json",
                "--out",
                meshes,
                "--seed",
                seed,
            ]
            cmd.extend(["--no-txt-ft"] if variant == "A" else ["--txt_ft", args.weights])
            cmd.extend(
                ["--no-app-seed"]
                if app is None
                else ["--app_seed", app, "--coords-dir", root / "coords" / f"seed_{seed}"]
            )
            print(f"[A11] {variant} seed={seed} app={app} -> {folder}", flush=True)
            if not all((meshes / u / f"{u}.glb").is_file() for u in uids):
                invoke(cmd, cfg, gpu=True)
            if args.evaluate:
                render_job(args, cfg, meshes, folder / "render")
                if app is None:
                    reports[seed] = score_job(args, cfg, folder, meshes, names)
        if args.evaluate:
            comparison[variant] = seed_summary(reports)
            if cfg.config.evaluation.get("all_metrics") is not False:
                table_rows.extend((f"{variant}/seed_{s}", values) for s, values in reports.items())
                if len(reports) > 1:
                    mean = comparison[variant]["mean"].copy()
                    if any(row["PSNR"] == "Infinity" for row in reports.values()):
                        mean["PSNR"] = "Infinity"
                    table_rows.append((f"{variant}/mean", mean))
        if args.evaluate and args.app_seeds:
            folders = [folder for _, app, folder in jobs if app is not None]
            app_report = score_job(
                args, cfg, folders[0], folders[0] / "meshes", names, [f / "render" for f in folders]
            )
            comparison[variant]["appearance"] = {
                "structure_seed": args.structure_seed,
                "app_seeds": args.app_seeds,
                "seed_spread": app_report["color"].get("seed_spread"),
                "report": folders[0] / "scores.json",
            }
    if args.evaluate:
        write_report(root / "comparison.json", comparison)
        if table_rows:
            from evaluate import metric_table

            metric_table(root / "comparison.csv", table_rows)
    print(f"A11_DONE {root}")


def source_glbs(source):
    return {
        p.stem: p
        for p in sorted(source.glob("*/*.glb"))
        if p.is_file() and p.parent.name == p.stem and is_component(p.stem)
    }


def a12_status(args):
    status = {}
    for tag, source in args.sources.items():
        folder = args.out / tag
        expected = set(source_glbs(source))
        parent_list = source.parents[2] / "uids.txt" if not args.glb else None
        if parent_list and parent_list.is_file():
            expected = set(preprocess.read_uids(parent_list))
        counts = {
            "source": str(source),
            "expected": len(expected),
            "missing_source": sorted(expected.difference(source_glbs(source))),
            "rounds": [],
        }
        for i in range(args.iterations + 1):
            step = folder / f"round_{i}"
            done = {
                uid for uid in expected if (step / "render" / uid / f"{args.view}.png").exists()
            }
            counts["rounds"].append(
                {"round": i, "rendered": len(done), "missing": sorted(expected - done)}
            )
        summary = folder / "summary.json"
        if summary.exists():
            counts["summary"] = json.loads(summary.read_text(encoding="utf-8"))
        status[tag] = counts
    print(json.dumps(status, indent=2, ensure_ascii=False))


def run_a12(args, cfg):
    if args.status:
        return a12_status(args)
    from evaluate import metric_table, render_brightness
    from inference import next_gain, scale_glb, tex_p99

    target = preprocess.target_brightness(cfg.data, args.frames, args.view, args.stimulus_threshold)
    table_rows = []
    for tag, source in args.sources.items():
        files = source_glbs(source)
        if not files:
            raise FileNotFoundError(f"No <uid>/<uid>.glb under {source}. Run a11-run or use --glb.")
        if not args.glb:
            expected = source.parents[2] / "uids.txt"
            if expected.exists() and set(files) != set(preprocess.read_uids(expected)):
                raise ValueError(f"Incomplete A11 source: {source}")
        root = args.out / tag
        if root.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(
            root.resolve()
        ):
            raise ValueError("Choose a separate A12 output outside the input mesh tree.")
        record_run(
            root,
            {
                "source": str(source.resolve()),
                "sha256": fingerprint(files.values()),
                "target": target,
                "iterations": args.iterations,
                "k_max": args.k_max,
                "percentile": args.percentile,
                "view": args.view,
                "alpha_threshold": args.alpha_threshold,
                "stimulus_threshold": args.stimulus_threshold,
                "rendering": OmegaConf.to_container(cfg.config.rendering, resolve=True),
            },
        )
        names = root / "uids.txt"
        names.write_text("\n".join(files) + "\n", encoding="utf-8")
        rows = {
            uid: {"p99": tex_p99(path, args.percentile), "k": 1.0} for uid, path in files.items()
        }
        summary = {"n": len(rows), "target": target, "rounds": []}
        for index in range(args.iterations + 1):
            folder = root / f"round_{index}"
            meshes = source if index == 0 else folder / "meshes"
            print(f"[A12] {tag} {index}/{args.iterations} -> {folder}", flush=True)
            if index:
                for uid, path in files.items():
                    row = rows[uid]
                    k, raw, cap = next_gain(
                        row["k"], target, row["brightness"], row["p99"], args.k_max
                    )
                    row.update(k=k, k_raw=raw, cap=cap, capped=raw > cap)
                    # k is cumulative. Always transform the original embedded texture.
                    scale_glb(path, meshes / uid / path.name, k)
            compare = args.evaluate and index in (0, args.iterations)
            # A single camera is equivalent only for view zero.
            views = 1 if args.view == 0 and not compare and index != args.iterations else None
            render_job(args, cfg, meshes, folder / "render", views)
            for uid, row in rows.items():
                b = render_brightness(
                    folder / "render" / uid / f"{args.view}.png", args.alpha_threshold
                )
                row.update(brightness=b, residual=b - target)
            write_report(folder / "brightness.json", rows)
            summary["rounds"].append(
                {
                    "round": index,
                    "mean_brightness": sum(r["brightness"] for r in rows.values()) / len(rows),
                    "mae": sum(abs(r["residual"]) for r in rows.values()) / len(rows),
                    "capped_fraction": sum(bool(r.get("capped")) for r in rows.values())
                    / len(rows),
                }
            )
            if compare:
                result = score_job(args, cfg, folder, meshes, names)
                if cfg.config.evaluation.get("all_metrics") is not False:
                    table_rows.append((f"{tag}/round_{index}", result))
            write_report(root / "summary.json", summary)
        print(f"A12_DONE {root / 'summary.json'}")
    if table_rows:
        metric_table(args.out / "comparison.csv", table_rows)


# endregion


def dispatch(args, cfg, argv, *, dry_run=False):
    cmd = args.command
    training = cmd in ("train", *STAGES) and not dry_run
    if training:
        print(f"[{time.strftime('%H:%M:%S')}] [INIT] 설정 확인 완료 | PyTorch 로딩 중", flush=True)
    needs_torch = cmd in (
        "v4", "v4-encz", "v4-predict",
        "a11-train",
        "train",
        "infer",
        "predict",
        "test",
        "check-trellis",
        "dino",
        "gen",
        "yawsel",
        "render",
        *STAGES,
    )
    if cmd in ("score", "evaluate"):
        if type(args.log_every) is not int or args.log_every < 0:
            raise ValueError("evaluation.log_every / --log-every must be a nonnegative integer.")
        if args.log_every and not dry_run:
            print("[EVAL] 평가 모듈 불러오는 중", file=sys.stderr, flush=True)
        score_settings(args, cfg, argv)
        needs_torch = not args.check_files and (
            args.nway or args.lpips or args.auto_fpd or args.fpd_checkpoint is not None
        )
    if needs_torch and not dry_run and not getattr(args, "check_data", False):
        try:
            import torch
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            raise ValueError(
                f"{cmd} requires PyTorch. Check the active Python environment."
            ) from exc
    if training:
        print(f"[{time.strftime('%H:%M:%S')}] [INIT] PyTorch {torch.__version__} | "
              "학습 장치 및 옵션 확인 중", flush=True)
    standalone = cmd in ("dino", "prep") and args.dino_backend == "dinov2"
    if (
        cmd in ("train", "infer", "predict", *STAGES) or (standalone and cmd == "dino")
    ) and not args.device:
        args.device = "auto" if dry_run else ("cuda" if torch.cuda.is_available() else "cpu")
    if cmd in ("prep", "dino") and (not 0 <= args.view <= 5 or not 0 <= args.thr <= 255):
        raise ValueError("DINO expects view 0 to 5 and a threshold between 0 and 255.")
    if cmd in ("train", *STAGES):
        train_settings(args, cfg)
    elif cmd in ("infer", "predict"):
        infer_settings(args, cfg, check_files=not dry_run)
    elif cmd in ("dino", "gen", "yawsel"):
        trellis_settings(args, cfg, check_files=not dry_run)
    elif cmd in ("a11-prep", "a11-train", "a11-run", "a12"):
        experiment_settings(args, cfg)
    elif cmd in pipeline.COMMANDS:
        pipeline.configure(args, cfg)
    elif cmd == "bri" and args.stats is None:
        args.stats = args.out.with_suffix(".json")
    if dry_run:
        print(
            json.dumps(
                {"config_file": str(cfg.source), **vars(args)},
                default=str,
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    if cmd in ("train", *STAGES):
        print(f"[{time.strftime('%H:%M:%S')}] [INIT] 장치 {args.device} | 학습 모듈 로딩 중",
              flush=True)
        from train.common import run_training

        run_training(args)
        if args.infer_after:
            # Use the actual S-3 output, even for --out_dir and --resume-from.
            final = args.out_dir / "model_final.pt"
            print(f"[INFER] S-3 최종 Bank와 가중치로 추론 시작 | {final}", flush=True)
            infer_args = build_parser(cfg).parse_args(["infer", "--ckpt", str(final)])
            infer_args.data_root, infer_args.repo = args.data_root, args.repo
            infer_args.enc_path, infer_args.enc_dir = args.enc_path, args.enc_dir
            infer_args.device, infer_args.out = args.device, args.infer_out
            if cfg.subject not in args.subs.split(","):
                infer_args.subs = args.subs.split(",")[0]
                print(f"[INFER] 학습한 첫 피험자 사용 | {infer_args.subs}", flush=True)
            infer_settings(infer_args, cfg)
            from inference import infer

            infer(infer_args, with_prompts=True)
    elif cmd in ("infer", "predict"):
        from inference import infer

        infer(args, with_prompts=cmd == "infer")
    elif cmd in pipeline.COMMANDS:
        pipeline.execute(args, cfg, invoke)
    elif cmd == "a11-prep":
        preprocess.prepare_slat(args)
    elif cmd == "a11-train" and args.check_data:
        print(json.dumps(preprocess.check_slat_files(args), indent=2))
    elif cmd == "a11-train":
        from train.common import run_text_lora

        run_text_lora(args)
    elif cmd == "a11-run":
        run_a11(args, cfg)
    elif cmd == "a12":
        run_a12(args, cfg)
    elif cmd == "prep":
        dino_args = preprocess.prepare_targets(args)
        if dino_args is not None:
            dino_args.extend(["--dino-backend", args.dino_backend])
            if standalone and args.device:
                dino_args.extend(["--device", args.device])
            invoke(dino_args, cfg, gpu=not standalone)
    elif cmd == "frames":
        preprocess.prepare_frames(
            args.data_root,
            args.out,
            workers=args.workers,
            eval_views=args.eval_views,
            limit=args.limit,
        )
    elif cmd == "appearance":
        preprocess.prepare_appearance(args.data_root, args.features, args.out)
    elif cmd in ("bri", "brightness"):
        preprocess.prepare_brightness(args)
    elif cmd == "check-trellis":
        from inference import check_trellis

        print(f"YAML = {cfg.source}", flush=True)
        check_trellis(args)
    elif cmd == "dino" and standalone:
        from inference import run_dinov2

        run_dinov2(args)
    elif cmd in ("dino", "gen", "yawsel"):
        from inference import run_trellis

        run_trellis(args)
    elif cmd == "demo":
        if args.pred or args.subject_dir:
            raise ValueError("Use gen for existing predictions. The demo picks a new example.")
        demo(cfg, argv[1:])
    elif cmd == "show-config":
        print(f"# YAML: {cfg.source}")
        print(OmegaConf.to_yaml(cfg.config, resolve=True), end="")
    elif cmd == "test":
        test = ROOT / "test" / "test_prism.py"
        if not test.is_file():
            raise FileNotFoundError("The test command needs test/test_prism.py from the ZIP.")
        raise SystemExit(
            subprocess.call([sys.executable, "-B", "-m", "unittest", "discover", "-v", "-s", "test", "-p", "test_*.py"], cwd=ROOT)
        )
    elif cmd == "prompts":
        from inference import write_prompts

        write_prompts(args)
    else:
        import evaluate

        handlers = {
            "render": evaluate.render_views,
            "yaw-apply": evaluate.apply_yaw_folder,
            "score": evaluate.evaluate,
            "evaluate": evaluate.evaluate,
        }
        handlers[cmd](args)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    # Read the YAML before argparse fills command defaults. Also accept
    # --config after a command and pass it to child processes exactly once.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    options, argv = parser.parse_known_args(argv)
    try:
        if (argv and argv[0] in ("train", *STAGES) and not options.dry_run
                and not {"--help", "-h"}.intersection(argv)):
            source = options.config or ROOT / "mind3d_pp.yaml"
            print(f"[{time.strftime('%H:%M:%S')}] [INIT] YAML 읽는 중 | {source}", flush=True)
        independent = bool(argv and argv[0] in (*pipeline.COMMANDS, "dino", "gen", "a12", "render", "check-trellis"))
        cfg = Settings(options.config, independent=independent)
        parser = build_parser(cfg)
        args = parser.parse_args(["--help"] if argv == ["help"] or not argv else argv)
        # Set CUDA visibility in the child before it imports torch. Score uses the
        # evaluation interpreter, rendering uses the separate TRELLIS interpreter.
        eval_id = None
        if args.command == "g33" and pipeline.g33_inputs.source_name(args, cfg) == "tokens":
            args.device = "cpu"
        if args.command == "render" or (args.command in pipeline.WORKERS and args.device == "cuda"):
            eval_id = args.gpu
        elif (
            args.command in ("score", "evaluate")
            and not args.check_files
            and str(args.device).startswith("cuda")
        ):
            if args.gpu is None:
                _, _, index = args.device.partition(":")
                args.gpu = int(index) if index else int(cfg.config.evaluation.get("gpu", 0))
            eval_id = args.gpu
            if os.getenv("PRISM_EVAL_WORKER"):
                args.device = "cuda:0"
        if not options.dry_run and eval_id is not None and not os.getenv("PRISM_EVAL_WORKER"):
            invoke(argv, cfg, gpu=args.command in GPU_COMMANDS, gpu_id=eval_id)
        elif (
            not options.dry_run
            and args.command in GPU_COMMANDS
            and not getattr(args, "check_data", False)
            and getattr(args, "dino_backend", None) != "dinov2"
            and cfg.trellis_python
            and not os.getenv("PRISM_GPU_WORKER")
        ):
            invoke(argv, cfg, gpu=True)
        else:
            dispatch(args, cfg, argv, dry_run=options.dry_run)
    except (OmegaConfBaseException, YAMLError) as exc:
        parser.error(f"Invalid YAML in {options.config or 'mind3d_pp.yaml'}: {exc}")
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        parser.error(str(exc))


# endregion


if __name__ == "__main__":
    main()
