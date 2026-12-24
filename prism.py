#!/usr/bin/env python3
"""ROI-Prism V14-5 through V14-11 and V15. Evaluate saved exports separately."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

from train.run_io import ISOLATED_VARIANTS, V146_VARIANTS, DIRECT_VARIANTS, VARIANTS, read_json

DEFAULT = Path(__file__).resolve().with_name("mind3d_pp.yaml")
# Shipped defaults are independent of both local YAML edits and deployment of extra files.
# Keep interpolations unresolved until after the selected server YAML has been merged.
_CONFIG_VERSION = "v14.11"
_EXPERIMENT_SECTIONS = VARIANTS
_DEFAULT_YAML = """\
device: null
paths:
  workspace: ~/fmri_prism_work
  data: ${paths.workspace}/fMRI-Shape
  targets: ${paths.workspace}/shape_targets
  outputs: ${paths.workspace}/outputs
  default_encoder: ${paths.workspace}/weights/ukb_encoder.pt
  encoder: null
  encoders: null
  gt_mesh: ${paths.workspace}/ShapeNetCore
  gt_views: ${paths.targets}/frames
preprocessing:
  workers: 4
  view: 0
  thr: 235
g33:
  encoder: null
  atlas_dir: null
  roi_masks: null
  mask_tau: 1.0
  peers: []
  dino: ${paths.targets}/dino
  dino_read_only: true
clip:
  model: ViT-H-14
  pretrained: laion2b_s32b_b79k
v1411a:
  out: ${paths.outputs}/roi_dino_v1411a
v1411ab:
  out: ${paths.outputs}/roi_dino_v1411ab
v1410a:
  out: ${paths.outputs}/roi_dino_v1410a
v1410ab:
  out: ${paths.outputs}/roi_dino_v1410ab
v149a2:
  out: ${paths.outputs}/roi_dino_v149a2
v149a3:
  out: ${paths.outputs}/roi_dino_v149a3
v148a:
  out: ${paths.outputs}/roi_dino_lora_v148a
  clip_rank: ${v145a.clip_rank}
v148ab:
  out: ${paths.outputs}/roi_dino_lora_v148ab
  clip_rank: ${v145a.clip_rank}
v147a:
  out: ${paths.outputs}/roi_dino_lora_v147a
  clip_rank: ${v145a.clip_rank}
v147ab:
  out: ${paths.outputs}/roi_dino_lora_v147ab
  clip_rank: ${v145a.clip_rank}
v146ab:
  out: ${paths.outputs}/roi_dino_lora_v146ab
  clip_rank: 8
v146abc:
  out: ${paths.outputs}/roi_dino_lora_v146abc
  clip_rank: 8
v146b:
  out: ${paths.outputs}/roi_dino_lora_v146b
  clip_rank: 8
v146random:
  out: ${paths.outputs}/roi_dino_lora_v146random
  clip_rank: 8
v145a:
  out: ${paths.outputs}/clip_roi_dino_v145a
  clip_rank: 8
v145b:
  out: ${paths.outputs}/clip_roi_dino_v145b
  clip_rank: 8
v145ab:
  out: ${paths.outputs}/clip_roi_dino_v145ab
  clip_rank: 8
method_cd:
  variant: v146ab
  subjects: [sub-0001, sub-0006, sub-0007]
  gpu: 0
  g33_bs: 8
  steps: 4000
  bs: 3
  accum: 8
  paired_bs: 6
  paired_accum: 4
  seed: 1
  hold: 0.0
  val_every: 250
  log_every: 50
  save_every: 500
  decoder_width: 256
  adapter_dim: 32
  decoder_lr: 0.0003
  logit_scale: 10.0
  sem_weight: 0.1
  dino_weight: 1.0
  global_weight: 1.0
  residual_weight: 1.0
  cache_dino: true
  dino_on_gpu: false
  bf16: true
trellis:
  image_model: microsoft/TRELLIS-image-large
  repo: null
  python: null
  seed: 42
  simplify: 0.95
  texture_size: 1024
a12:
  iterations: 2
  k_max: 3.0
  percentile: 99.0
  view: 0
  stimulus_threshold: 235
  alpha_threshold: 127
rendering:
  res: 512
  views: 6
  elev: 30
evaluation:
  fpd_checkpoint: null
  device: cpu
model:
  params:
    fmri_encoder_config:
      patch_size: 16
      image_size: [256, 256]
      embed_dim: 1024
      num_heads: 16
      drop_rate: 0.01
      in_chans: 1
      encoder_depth: 24
"""


def optional_path(value):
    return Path(value).expanduser().absolute() if value else None


def csv_option(values):
    return values if isinstance(values, str) else ",".join(values)


def _read_config(path):
    """An empty experiment section or output field should inherit its default."""
    config = OmegaConf.load(path)
    if not OmegaConf.is_dict(config):
        raise ValueError(f"Expected a YAML mapping in {path}")
    for name in ("method_cd", *_EXPERIMENT_SECTIONS):
        if name not in config and not OmegaConf.is_missing(config, name):
            continue
        section = config.get(name)
        if section is None:
            del config[name]
        elif not OmegaConf.is_dict(section):
            raise ValueError(f"Expected a YAML mapping for {name} in {path}")
        elif "out" in section or OmegaConf.is_missing(section, "out"):
            # Inspect raw values so interpolation uses the merged paths, not this layer.
            raw = OmegaConf.to_container(section, resolve=False)["out"]
            if raw is None or (isinstance(raw, str) and raw.strip() in ("", "???")):
                del section["out"]
    return config


class Settings:
    """Merge partial server YAML with the current training defaults."""

    def __init__(self, config=DEFAULT):
        self.source = optional_path(config or DEFAULT)
        source = _read_config(self.source)
        cfg = OmegaConf.merge(OmegaConf.create(_DEFAULT_YAML), source)
        # Ignore obsolete variant selection in old server YAML. No Bank import options.
        if cfg.method_cd.variant not in VARIANTS:
            if cfg.method_cd.variant not in ("c", "cd", "c2", "v143", "v144b"):
                raise ValueError(f"method_cd.variant must be one of {VARIANTS}")
            print(
                f"[CONFIG] Unsupported YAML variant {cfg.method_cd.variant!r}. "
                "Defaulting to v146ab unless --variant is specified.",
                file=sys.stderr,
            )
            cfg.method_cd.variant = "v146ab"
        if not cfg.g33.roi_masks and not cfg.g33.atlas_dir:
            cfg.g33.roi_masks = (cfg.get("training") or {}).get("roi_masks")
        self.config = cfg
        self.data = optional_path(cfg.paths.data)

    def output_root(self, mode=None):
        """Use one default path for preprocessing, training, generation and scoring."""
        if mode in (None, "auto"):
            mode = self.config.method_cd.variant
        if mode not in VARIANTS:
            raise ValueError(f"Unknown mode {mode}")
        return optional_path(self.config[mode].out)


def _options(argv):
    from train.pipeline import CHAIN, STAGES
    from train.roi_masks import ROI_NAMES

    first = argparse.ArgumentParser(add_help=False)
    first.add_argument("--config", type=Path, default=DEFAULT)
    first.add_argument(
        "--dry-run", action="store_true", help="Print the plan without writing or loading models."
    )
    opts, _ = first.parse_known_args(argv)
    if opts.dry_run:
        print(f"[CONFIG {_CONFIG_VERSION}] script={Path(__file__).resolve()}", flush=True)
        print(
            f"[CONFIG] yaml={optional_path(opts.config).resolve()} | python={sys.executable}",
            flush=True,
        )
    cfg = Settings(opts.config)
    c = cfg.config
    v = c.method_cd
    p = argparse.ArgumentParser(description=__doc__, parents=[first])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("v15", help="Train V15 from scratch (v15 --help)")
    commands = {
        CHAIN: "G33 → DINO → V4 → prediction → TRELLIS → A12",
        "g33": "Build a new ROI Bank and cache queries for this run",
        "dino": "Validate DINO targets (V14-7 through V14-11 always read an existing cache)",
        "v4": "Train a V14 decoder on this run's Bank",
        "v4-predict": "Predict from a saved decoder and test fMRI",
        "gen": "Generate GLBs from an existing prediction export",
        "a12": "Correct brightness and render original and corrected views",
        "frames": "Extract stimulus frames into paths.targets/frames",
        "check-trellis": "Test the configured TRELLIS Python environment",
        "render": "Render an existing GLB directory",
        "test": "Run the offline unit tests",
    }
    for name, desc in commands.items():
        q = sub.add_parser(name, help=desc, description=desc)
        q.add_argument("--dry-run", action="store_true", default=argparse.SUPPRESS)
        q.add_argument("--config", type=Path, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
        if name == "test":
            continue
        if name == "frames":
            q.add_argument("--eval-views", "--eval_views", action="store_true")
            q.add_argument("--limit", type=int, default=0)
            q.add_argument("--workers", type=int, default=c.preprocessing.workers)
            continue
        q.add_argument("--gpu", type=int, default=v.gpu)
        if name == "check-trellis":
            continue
        if name == "render":
            q.add_argument("--glb", type=Path, required=True)
            q.add_argument("--out", type=Path, required=True)
            q.add_argument("--views", type=int, default=c.rendering.views)
            continue
        if name not in ("gen", "a12"):
            q.add_argument("--device", help="cpu, cuda or cuda:N")
        q.add_argument("--out", type=Path, help="V14 experiment root")
        q.add_argument("--resume", action="store_true")
        if name != "dino":
            q.add_argument("--subs", "--subject", default=csv_option(v.subjects))
        if name == CHAIN:
            q.add_argument("--from-stage", choices=STAGES, default="g33")
            q.add_argument("--to-stage", choices=STAGES, default="a12")
        if name in (CHAIN, "v4-predict", "gen", "a12"):
            q.add_argument("--drop-roi", type=str.upper, choices=ROI_NAMES)
            q.add_argument("--limit", type=int, default=0, help="Limit test predictions only")
        q.add_argument("--variant", "--mode", choices=VARIANTS, default=v.variant)
        if name in (CHAIN, "v4-predict", "v4", "gen", "a12"):
            q.add_argument("--steps", type=int, default=v.steps)
        if name in (CHAIN, "g33", "v4", "v4-predict", "a12"):
            q.add_argument("--hold", type=float, default=None)
        if name in (CHAIN, "g33", "v4"):
            q.add_argument("--log-every", type=int, default=v.log_every)
        if name in (CHAIN, "g33", "v4-predict"):
            q.add_argument("--g33-bs", type=int, default=v.g33_bs)
        if name in (CHAIN, "g33"):
            q.add_argument("--peers", default=csv_option(c.g33.peers or []))
            masks = q.add_mutually_exclusive_group()
            masks.add_argument("--atlas-dir", type=Path)
            masks.add_argument("--roi-masks", type=Path)
            q.add_argument("--g33-encoder", default=c.g33.encoder)
            q.add_argument("--mask-tau", type=float, default=c.g33.mask_tau)
            if name == "g33":
                q.add_argument("--train-only", action="store_true")
        if name in (CHAIN, "dino", "v4"):
            q.add_argument("--dino", type=Path, default=optional_path(c.g33.dino))
            q.add_argument(
                "--dino-read-only",
                action=argparse.BooleanOptionalAction,
                default=None,
                help="Validate without extracting. V14-7 through V14-11 always use existing files.",
            )
        if name in (CHAIN, "v4"):
            base = q.add_mutually_exclusive_group()
            base.add_argument(
                "--base-checkpoint",
                type=Path,
                help="v1411ab only. Initialize from a trained v149a3/decoder_STEP.pt. Never reads an old bank.pt.",
            )
            base.add_argument(
                "--base-steps",
                type=int,
                help="v1411ab only. Fit an in-run 9A-3 base before freezing it (default: --steps).",
            )
            q.add_argument("--clip-model")
            q.add_argument("--clip-pretrained")
            q.add_argument(
                "--clip-rank",
                type=int,
                help="OpenCLIP text Q/V LoRA rank (V14-5 through V14-8 only)",
            )
            q.add_argument(
                "--paired",
                action=argparse.BooleanOptionalAction,
                default=None,
                help="Sample same-subject, same-category UID pairs (default for V14-6)",
            )
            q.add_argument("--bs", type=int)
            q.add_argument("--accum", type=int)
            for key, kind in (
                ("logit_scale", float),
                ("sem_weight", float),
                ("seed", int),
                ("save_every", int),
                ("val_every", int),
                ("decoder_width", int),
                ("adapter_dim", int),
                ("decoder_lr", float),
                ("dino_weight", float),
                ("global_weight", float),
                ("residual_weight", float),
            ):
                q.add_argument("--" + key.replace("_", "-"), type=kind, default=v[key])
            for key in ("bf16", "cache_dino", "dino_on_gpu"):
                q.add_argument(
                    "--" + key.replace("_", "-"),
                    action=argparse.BooleanOptionalAction,
                    default=v[key],
                )
    a = p.parse_args(argv)
    if hasattr(a, "dino_read_only"):
        if a.variant in ISOLATED_VARIANTS:
            if a.dino_read_only is False:
                raise ValueError(
                    f"{a.variant} requires existing DINO targets. Omit --no-dino-read-only."
                )
            a.dino_read_only = True
        elif a.dino_read_only is None:
            a.dino_read_only = c.g33.dino_read_only
    if hasattr(a, "paired"):
        if a.variant in DIRECT_VARIANTS and a.clip_rank is not None:
            raise ValueError(
                f"Omit --clip-rank for {a.variant}. It uses frozen CLIP prototypes only."
            )
        if a.paired is None:
            a.paired = a.variant in V146_VARIANTS
        if a.bs is None:
            a.bs = v.paired_bs if a.paired else v.bs
        if a.accum is None:
            a.accum = v.paired_accum if a.paired else v.accum
    a.explicit_gpu = any(arg == "--gpu" or arg.startswith("--gpu=") for arg in argv)
    return cfg, a


def _names(csv):
    from preprocess import is_component

    names = [s.strip() for s in csv.split(",")]
    if not all(map(is_component, names)) or len(set(names)) != len(names):
        raise ValueError("Use unique, comma-separated subject names.")
    return names


def _configure_g33_encoder(c, a):
    """Resolve raw inputs only when G33 may have to encode scans."""
    a.tau = a.mask_tau
    if not a.atlas_dir and not a.roi_masks:
        a.atlas_dir = c.g33.atlas_dir
        a.roi_masks = c.g33.roi_masks
    if a.atlas_dir and a.roi_masks:
        raise ValueError("Choose one of g33.atlas_dir and g33.roi_masks")
    a.atlas_dir = optional_path(a.atlas_dir)
    if not a.atlas_dir:
        a.roi_masks = optional_path(a.roi_masks or optional_path(c.paths.outputs) / "roi_masks")
    pattern = a.g33_encoder
    if not pattern:
        if c.paths.encoder and c.paths.encoders:
            raise ValueError("Choose one of paths.encoder or paths.encoders")
        pattern = (
            str(Path(c.paths.encoders) / "sub{number}_encoder.pt")
            if c.paths.encoders
            else c.paths.encoder or c.paths.default_encoder
        )
    if not pattern or not 0 < a.tau < math.inf:
        raise ValueError("Set --g33-encoder and a positive --mask-tau")
    a.encoders = {
        s: optional_path(str(pattern).replace("{subject}", s).replace("{number}", s[-2:]))
        for s in a.peers
    }
    a.encoder_config = OmegaConf.to_container(c.model.params.fmri_encoder_config, resolve=True)


def configure(cfg, a):
    from train.pipeline import make_plan, needs_trellis, validate_training

    c = cfg.config
    plan = make_plan(a)
    if a.command == "test":
        return plan
    if (
        getattr(a, "base_steps", None) is not None
        or getattr(a, "base_checkpoint", None) is not None
    ):
        if "v4" not in plan or a.variant != "v1411ab":
            raise ValueError("--base-steps and --base-checkpoint are only for v1411ab training.")
        if a.base_checkpoint:
            a.base_checkpoint = a.base_checkpoint.expanduser().resolve()
    a.data_root = cfg.data
    a.targets = optional_path(c.paths.targets)
    a.frames = optional_path(c.paths.gt_views or a.targets / "frames")
    if a.command == "frames":
        if a.frames.resolve() != (a.targets / "frames").resolve():
            raise ValueError(
                "frames writes paths.targets/frames. Use this location for paths.gt_views before extraction."
            )
        return plan
    if a.gpu < 0:
        raise ValueError("Expected a nonnegative GPU index")
    a.device = (
        getattr(a, "device", None)
        or (None if a.explicit_gpu else c.get("device"))
        or f"cuda:{a.gpu}"
    )
    if a.device == "cuda":
        a.device = f"cuda:{a.gpu}"
    if a.device != "cpu" and not (a.device.startswith("cuda:") and a.device[5:].isdigit()):
        raise ValueError("Use --device cpu or cuda:N.")
    if a.device.startswith("cuda:"):
        index = int(a.device.split(":")[1])
        if a.explicit_gpu and index != a.gpu:
            raise ValueError("Use the same CUDA device index for --device and --gpu.")
        a.gpu = index
    if needs_trellis(a, plan):
        if not c.get("trellis"):
            raise ValueError("Set trellis in the YAML for this stage.")
        a.trellis_repo = optional_path(c.trellis.repo)
        a.trellis_python = optional_path(c.trellis.python)
        a.model = str(Path(c.trellis.image_model).expanduser())
        a.gen_seed = c.trellis.seed
        a.simplify = c.trellis.simplify
        a.texture_size = c.trellis.texture_size
        a.res = c.rendering.res
        a.elev = c.rendering.elev
    if a.command == "check-trellis":
        return plan
    a.out = optional_path(a.out) or cfg.output_root(getattr(a, "variant", None))
    if a.command == "render":
        a.glb = optional_path(a.glb)
        return plan
    if hasattr(a, "hold") and a.hold is None:
        receipt = a.out / a.variant / "manifest.json"
        if "g33" not in plan and receipt.is_file():
            a.hold = read_json(receipt)["hold"]
        elif "g33" not in plan and (a.out / "roi_bank/manifest.json").is_file():
            a.hold = read_json(a.out / "roi_bank/manifest.json")["hold"]
        else:
            a.hold = c.method_cd.hold
    a.view = c.preprocessing.view
    a.thr = c.preprocessing.thr
    if "a12" in plan:
        a.a12 = {
            key: c.a12[key]
            for key in (
                "iterations",
                "k_max",
                "percentile",
                "view",
                "alpha_threshold",
                "stimulus_threshold",
            )
        }
    if hasattr(a, "subs"):
        a.subs = sorted(_names(a.subs))

    if "v4" in plan:
        if a.variant not in DIRECT_VARIANTS and a.clip_rank is None:
            a.clip_rank = c[a.variant].clip_rank
        validate_training(a)
        if a.dino_on_gpu and (not a.cache_dino or a.device == "cpu"):
            raise ValueError("--dino-on-gpu requires --cache-dino and a CUDA device.")
        clip = c.get("clip") or OmegaConf.create(_DEFAULT_YAML).clip
        a.clip_model = a.clip_model or clip.model
        a.clip_pretrained = a.clip_pretrained or clip.pretrained
        if a.clip_pretrained and a.clip_pretrained.startswith("~"):
            a.clip_pretrained = str(Path(a.clip_pretrained).expanduser())
        if not a.clip_model or not a.clip_pretrained:
            raise ValueError("Specify an OpenCLIP model and a pretrained tag or local weights.")
    if "dino" in plan:
        a.dino = optional_path(a.dino)
        if not a.dino:
            raise ValueError("Set g33.dino or --dino to the training DINO cache directory.")
    if a.variant in ISOLATED_VARIANTS and ("g33" in plan or "v4" in plan):
        cache = optional_path(getattr(a, "dino", c.g33.dino))
        if cache and a.out.resolve().is_relative_to(cache.resolve()):
            raise ValueError("Use a separate --out outside the read-only DINO directory.")
    if "g33" in plan:
        a.bank_dir = a.out / "roi_bank"
        peers = _names(a.peers) if a.peers else []
        a.peers = sorted(set(a.subs + peers))
        _configure_g33_encoder(c, a)
    if (
        any(getattr(a, k, 1) < 1 for k in ("bs", "accum", "steps", "log_every", "g33_bs"))
        or any(getattr(a, k, 0) < 0 for k in ("save_every", "val_every", "limit"))
        or not 0 <= getattr(a, "hold", 0) < 1
    ):
        raise ValueError("Invalid step, batch size, limit, interval or holdout.")
    return plan


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "v15" in argv:
        first = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        first.add_argument("--config", type=Path, default=DEFAULT)
        first.add_argument("--dry-run", action="store_true")
        opts, remaining = first.parse_known_args(argv)
        if remaining[:1] == ["v15"]:
            from train.v15_cli import run

            return run(argv, Settings(opts.config), sys.modules[__name__])
    from train.pipeline import execute

    cfg, a = _options(argv)
    plan = configure(cfg, a)
    if a.dry_run and hasattr(a, "log_every"):
        print(f"[CONFIG] log_every={a.log_every} | out={a.out}", flush=True)
    execute(a, plan)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError) as exc:
        sys.exit(f"[ERROR] {exc}")
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
