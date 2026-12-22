#!/usr/bin/env python3
"""ROI-Prism V14-4B, V14-3, C-2, C and C+D. Score saved results separately with evaluate_v4.py."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

from train.run_io import VARIANTS

DEFAULT = Path(__file__).resolve().with_name("mind3d_pp.yaml")
# Shipped defaults are independent of both local YAML edits and deployment of extra files.
# Keep interpolations unresolved until after the selected server YAML has been merged.
_CONFIG_VERSION = "v14.4B"
_V143_OPTIONS = ("branch_steps", "geometry_steps", "decoder_rank")
_CLIP_LOSSES = ("logit_scale", "sem_weight", "app_weight")
_FLOW_OPTIONS = ("flow_weight", "flow_lr", "rank", "alpha", "tok_noise", "p_uncond")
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
  reuse_g33: null
  dino_read_only: false
  reuse_bank: null
clip:
  model: ViT-H-14
  pretrained: laion2b_s32b_b79k
  batch_size: 16
  reuse: null
v144b:
  out: ${paths.outputs}/clip_roi_dino_v144b
  clip_rank: 8
v143:
  out: ${paths.outputs}/clip_roi_dino_v143
  branch_steps: 1000
  geometry_steps: 2000
  clip_rank: 8
  decoder_rank: 8
method_cd:
  variant: cd
  out: ${paths.outputs}/roi_prism_v14
  subjects:
  - sub-0001
  - sub-0006
  - sub-0007
  gpu: 0
  g33_bs: 8
  steps: 4000
  bs: 3
  accum: 8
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
  app_weight: 0.1
  dino_weight: 1.0
  global_weight: 1.0
  residual_weight: 1.0
  voxels: ${paths.targets}/voxels
  zgt: null
  encz_bs: 8
  skip_corrupt_obj: false
  flow_weight: 1.0
  flow_lr: 1.0e-05
  rank: 64
  alpha: 64.0
  tok_noise: 0.36
  p_uncond: 0.1
  grad_ckpt: true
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
      image_size:
      - 256
      - 256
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
    for name in ("method_cd", "v143", "v144b"):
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
    """Keep v11/v12 paths and cohorts separate from the v14 optimization settings."""

    def __init__(self, config=DEFAULT):
        self.source = optional_path(config or DEFAULT)
        # The editable server YAML may itself be a partial v13 or legacy config.
        # Use only the selected YAML. Never leak the local output path into another run.
        source = _read_config(self.source)
        cfg = OmegaConf.merge(OmegaConf.create(_DEFAULT_YAML), source)
        self.legacy_outputs = []
        supplied = source.get("method_cd", {})
        for section in ("v4", "method_a"):
            if not source.get(section):
                continue
            old = cfg[section]
            if old.get("out"):
                self.legacy_outputs.append(optional_path(old.out).resolve())
            for key in ("subjects", "gpu", "steps", "seed", "hold", "g33_bs"):
                if key in old and key not in supplied:
                    cfg.method_cd[key] = old[key]
            if section == "v4" and old.get("voxels") and "voxels" not in supplied:
                cfg.method_cd.voxels = old.voxels
        if cfg.method_cd.variant not in VARIANTS:
            raise ValueError(f"method_cd.variant must be one of {VARIANTS}")
        if (
            not cfg.g33.roi_masks
            and not cfg.g33.atlas_dir
            and cfg.get("training", {}).get("roi_masks")
        ):
            cfg.g33.roi_masks = cfg.training.roi_masks
        if "method_cd" not in source and ("method_a" in source or "v4" in source):
            # A legacy reuse_bank may point to a v11 folder that no longer exists.
            cfg.g33.reuse_bank = None
        self.config = cfg
        self.data = optional_path(cfg.paths.data)

    def output_root(self, mode=None):
        """Use one default path for preprocessing, training, generation and scoring."""
        if mode in (None, "auto"):
            mode = self.config.method_cd.variant
        section = self.config[mode] if mode in ("v143", "v144b") else self.config.method_cd
        return optional_path(section.out)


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
    commands = {
        CHAIN: "G33 → DINO (+ CLIP for C/CD/V14-3, shapes for CD) → V4 → prediction → TRELLIS → A12",
        "g33": "Build or reuse the frozen ROI Bank and cache queries",
        "clip": "Cache training-image and category-text embeddings",
        "dino": "Cache missing training-split DINOv2 targets",
        "shapes": "Prepare 3D shape targets for D from training objects only",
        "v4": "Fit V14-4B (semantic and DINO), V14-3, C-2, C or C+D",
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
        if name not in ("clip", "dino", "shapes"):
            q.add_argument("--subs", "--subject", default=csv_option(v.subjects))
        if name == CHAIN:
            q.add_argument("--from-stage", choices=STAGES, default="g33")
            q.add_argument("--to-stage", choices=STAGES, default="a12")
        if name in (CHAIN, "v4-predict", "gen", "a12"):
            q.add_argument("--drop-roi", type=str.upper, choices=ROI_NAMES)
            q.add_argument("--limit", type=int, default=0, help="Limit test predictions only")
        if name != "shapes":
            aliases = ("--mode",) if name in ("v4-predict", "gen", "a12") else ()
            q.add_argument(
                "--variant",
                *aliases,
                choices=VARIANTS,
                default=v.variant,
                help="v144b: semantic FiLM + DINO | v143: independent CLIP block tuning | c2: ROI to DINO | "
                "c: add CLIP heads | cd: add CLIP heads and D flow",
            )
        if name in (CHAIN, "v4-predict", "v4", "gen", "a12"):
            q.add_argument("--steps", type=int, default=v.steps)
        if name in (CHAIN, "g33", "v4", "v4-predict", "clip", "a12", "shapes"):
            q.add_argument("--hold", type=float, default=v.hold)
        if name in (CHAIN, "g33", "clip", "v4"):
            q.add_argument(
                "--reuse-v12",
                type=Path,
                help="Reuse compatible v12 Bank and queries. C and CD also read CLIP targets.",
            )
        if name in (CHAIN, "g33", "clip", "v4", "shapes"):
            q.add_argument("--log-every", type=int, default=v.log_every)
        if name in (CHAIN, "g33", "v4-predict"):
            q.add_argument("--g33-bs", type=int, default=v.g33_bs)
        if name in (CHAIN, "g33", "v4", "v4-predict"):
            q.add_argument("--peers", default=csv_option(c.g33.peers or []))
            q.add_argument(
                "--reuse-g33",
                type=Path,
                help="Existing experiment root containing roi_bank and subject G33 queries. "
                "Verify and copy without encoding. Also require complete DINO files.",
            )
        if name in (CHAIN, "g33"):
            masks = q.add_mutually_exclusive_group()
            masks.add_argument("--atlas-dir", type=Path)
            masks.add_argument("--roi-masks", type=Path)
            q.add_argument("--g33-encoder", default=c.g33.encoder)
            q.add_argument("--mask-tau", type=float, default=c.g33.mask_tau)
            q.add_argument("--reuse-bank", type=Path)
            if name == "g33":
                q.add_argument("--train-only", action="store_true")
        if name in (CHAIN, "dino", "v4"):
            q.add_argument("--dino", type=Path, default=optional_path(c.g33.dino))
            q.add_argument(
                "--dino-read-only",
                action="store_true",
                default=c.g33.dino_read_only,
                help="Validate the existing DINO cache without writing or extracting.",
            )
        if name in (CHAIN, "clip", "v4"):
            q.add_argument("--reuse-clip", type=Path)
            q.add_argument("--clip-model")
            q.add_argument("--clip-pretrained")
            q.add_argument("--clip-bs", type=int)
        if name in (CHAIN, "v4", "shapes"):
            q.add_argument("--zgt", type=Path, help="Read-only TRELLIS zgt cache")
            q.add_argument("--voxels", type=Path)
            q.add_argument("--gt-mesh", type=Path)
            q.add_argument("--encz-bs", type=int)
            q.add_argument(
                "--skip-corrupt-obj",
                action=argparse.BooleanOptionalAction,
                help="Mask D only on unreadable ShapeNet OBJ members and log affected UIDs",
            )
        if name in (CHAIN, "v4"):
            q.add_argument("--clip-rank", type=int, help="OpenCLIP LoRA rank for V14-3 or V14-4B")
            for key in _V143_OPTIONS:
                q.add_argument("--" + key.replace("_", "-"), type=int, help="V14-3 only")
            for key, kind in (
                ("bs", int),
                ("accum", int),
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
            for key in (*_CLIP_LOSSES, *_FLOW_OPTIONS):
                q.add_argument("--" + key.replace("_", "-"), type=int if key == "rank" else float)
            for key in ("bf16", "cache_dino", "dino_on_gpu", "grad_ckpt"):
                q.add_argument(
                    "--" + key.replace("_", "-"),
                    action=argparse.BooleanOptionalAction,
                    default=None if key == "grad_ckpt" else v[key],
                )
    a = p.parse_args(argv)
    # Cache defaults apply to preprocessing/training. Later generation normally
    # reads the imported snapshot even if the original disk is no longer mounted.
    if a.command in (CHAIN, "v4", "g33") and getattr(a, "from_stage", None) not in ("gen", "a12"):
        if not (getattr(a, "reuse_bank", None) or a.reuse_v12):
            a.reuse_g33 = a.reuse_g33 or optional_path(c.g33.reuse_g33)
    a.explicit_gpu = any(arg == "--gpu" or arg.startswith("--gpu=") for arg in argv)
    return cfg, a


def _names(csv):
    from preprocess import is_component

    names = [s.strip() for s in csv.split(",")]
    if not all(map(is_component, names)) or len(set(names)) != len(names):
        raise ValueError("Use unique, comma-separated subject names.")
    return names


def _configure_g33_encoder(c, a, reuse):
    """Resolve raw inputs only when G33 may have to encode scans."""
    a.tau = a.mask_tau
    a.reuse_v12 = reuse
    a.reuse_bank = reuse / "roi_bank" if reuse else optional_path(a.reuse_bank or c.g33.reuse_bank)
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
    if getattr(a, "variant", None) == "v144b":
        # Only explicit options have values here. Unused YAML fields remain untouched.
        for key in (
            "app_weight",
            "reuse_clip",
            "clip_bs",
            *_V143_OPTIONS,
            *_FLOW_OPTIONS,
            "grad_ckpt",
            "zgt",
            "voxels",
            "encz_bs",
            "gt_mesh",
            "skip_corrupt_obj",
        ):
            if getattr(a, key, None) is not None:
                raise ValueError(f"--{key.replace('_', '-')} does not apply to --variant v144b")
    plan = make_plan(a)
    if a.command == "test":
        return plan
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
    reuse = optional_path(getattr(a, "reuse_v12", None))
    if getattr(a, "reuse_g33", None) and "g33" not in plan:
        raise ValueError("--reuse-g33 applies to Bank preparation, training or prediction.")
    if "g33" in plan and a.reuse_g33:
        a.reuse_g33 = optional_path(a.reuse_g33)
        source, dest = a.reuse_g33.resolve(), a.out.resolve()
        if source.is_relative_to(dest) or dest.is_relative_to(source):
            raise ValueError("--reuse-g33 and --out must be separate experiment roots.")
        if reuse or getattr(a, "reuse_bank", None):
            raise ValueError("Choose only one of --reuse-g33, --reuse-bank or --reuse-v12.")
        if a.command == "v4":
            a.train_only = True
        if "dino" in plan:
            a.dino_read_only = True
    if (
        any(a.out.resolve().is_relative_to(old) for old in cfg.legacy_outputs)
        or (reuse and a.out.resolve().is_relative_to(reuse.resolve()))
        or (a.out / "method_a").exists()
        or (a.out / "v4_shared").exists()
        or any(a.out.glob("*/v4/manifest.json"))
        or any(a.out.glob("*/g33/train/profiles"))
    ):
        raise ValueError(
            "This is a v11/v12 output directory. Choose a separate --out and optionally --reuse-v12."
        )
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

    # Resolve only defaults used by this plan. C-2 can run without CLIP or flow settings.
    def apply_method_defaults(keys):
        for key in keys:
            if getattr(a, key) is None:
                setattr(a, key, c.method_cd[key])

    if "v4" in plan:
        if a.variant in ("v143", "v144b"):
            if a.clip_rank is None:
                a.clip_rank = c[a.variant].clip_rank
        elif a.clip_rank is not None:
            raise ValueError("--clip-rank requires --variant v143 or v144b.")
        if a.variant == "v143":
            for key in _V143_OPTIONS:
                if getattr(a, key) is None:
                    setattr(a, key, c.v143[key])
        elif any(getattr(a, key) is not None for key in _V143_OPTIONS):
            raise ValueError("Branch schedule and decoder rank require --variant v143.")
        if a.variant == "v144b":
            apply_method_defaults(("logit_scale", "sem_weight"))
        elif "clip" in plan:
            apply_method_defaults(_CLIP_LOSSES)
        if "shapes" in plan:
            apply_method_defaults((*_FLOW_OPTIONS, "grad_ckpt"))
        validate_training(a)
        if a.dino_on_gpu and (not a.cache_dino or a.device == "cpu"):
            raise ValueError("--dino-on-gpu requires --cache-dino and a CUDA device.")
    if "shapes" in plan:
        apply_method_defaults(("voxels", "zgt", "encz_bs", "skip_corrupt_obj"))
        a.gt_mesh = optional_path(a.gt_mesh or c.paths.gt_mesh)
        a.voxels = optional_path(a.voxels)
        a.zgt = optional_path(a.zgt)
        if not a.voxels or a.encz_bs < 1:
            raise ValueError("Specify a voxel cache path and positive --encz-bs.")
    if "clip" in plan or ("v4" in plan and a.variant == "v144b"):
        clip = c.get("clip") or OmegaConf.create(_DEFAULT_YAML).clip
        a.clip_model = a.clip_model or clip.model
        a.clip_pretrained = a.clip_pretrained or clip.pretrained
        if a.clip_pretrained and a.clip_pretrained.startswith("~"):
            a.clip_pretrained = str(Path(a.clip_pretrained).expanduser())
        if a.variant == "v144b" and (not a.clip_model or not a.clip_pretrained):
            raise ValueError("Specify an OpenCLIP model and a pretrained tag or local weights.")
    if "clip" in plan:
        a.reuse_clip = (
            reuse / "clip/targets.pt" if reuse else optional_path(a.reuse_clip or clip.reuse)
        )
        if a.clip_bs is None:
            a.clip_bs = clip.batch_size
        if a.clip_bs < 1:
            raise ValueError("Use a positive --clip-bs.")
    if hasattr(a, "dino"):
        a.dino = optional_path(a.dino)
    if "g33" in plan:
        a.peers = sorted(set(a.subs + (_names(a.peers) if a.peers else [])))
        a.bank_dir = a.out / "roi_bank"
        if not a.reuse_g33:
            _configure_g33_encoder(c, a, reuse)
    if (
        any(getattr(a, k, 1) < 1 for k in ("bs", "accum", "steps", "log_every", "g33_bs"))
        or any(getattr(a, k, 0) < 0 for k in ("save_every", "val_every", "limit"))
        or not 0 <= getattr(a, "hold", 0) < 1
    ):
        raise ValueError("Invalid step, batch size, limit, interval or holdout.")
    return plan


def main(argv=None):
    from train.pipeline import execute

    cfg, a = _options(sys.argv[1:] if argv is None else argv)
    plan = configure(cfg, a)
    if a.dry_run and hasattr(a, "log_every"):
        print(f"[CONFIG] log_every={a.log_every} | out={a.out}", flush=True)
    execute(a, plan)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"[ERROR] {exc}")
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
