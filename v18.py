"""Run ROI-PRISM V18 directly from the project root, alongside prism.py."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def mode(value):
    name = value.lower().replace("-", "").replace("+", "").removeprefix("v18")
    if name not in ("a", "ab"):
        raise argparse.ArgumentTypeError("Choose a or ab")
    return name


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "command", choices=("imports", "test", "check", "train", "evaluate", "diagnose")
    )
    p.add_argument("--config", type=Path, default=ROOT / "mind3d_pp.yaml")
    p.add_argument("--variant", "--mode", type=mode, metavar="{a,ab}")
    p.add_argument(
        "--out",
        "--root",
        type=Path,
        help="Exact run directory, with no automatic suffix",
    )
    p.add_argument("--subs")
    for name in ("data-root", "dino", "gt-dino", "gt-mesh", "cache-dir"):
        p.add_argument("--" + name, type=Path)
    p.add_argument(
        "--g33-encoder", help="Existing ViT file, may contain {subject} or {number}"
    )
    masks = p.add_mutually_exclusive_group()
    masks.add_argument("--atlas-dir", type=Path)
    masks.add_argument("--roi-masks", type=Path)
    p.add_argument(
        "--layers", nargs=3, type=int, help="One-based ViT taps, default 8 16 24"
    )
    p.add_argument(
        "--teacher",
        choices=["cd", "dino"],
        help="Training reference distances. Default cd",
    )
    p.add_argument(
        "--skip-corrupt-gt",
        action="store_true",
        help="Mask corrupt ZIP members only in the fit CD loss. Retain fMRI/DINO and all test objects.",
    )
    p.add_argument(
        "--test-cd",
        action="store_true",
        help="Also compare stages to held-out GT geometry in diagnose",
    )
    p.add_argument(
        "--split", choices=["val", "test"], default="test", help="Evaluation split"
    )
    p.add_argument(
        "--val-per-class",
        type=int,
        help="Hold out a fixed subset of training IDs. Default 0",
    )
    p.add_argument("--device", choices=["cuda", "cpu"])
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument(
        "--bf16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Frozen ViT only",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--save-features",
        action="store_true",
        help="Save full predictions in report folder",
    )
    p.add_argument("--lr", type=float)
    for name, default in (
        ("steps", 20000),
        ("seed", None),
        ("width", None),
        ("bs", None),
        ("accum", None),
        ("sync-every", None),
        ("save-every", None),
        ("log-every", 20),
        ("batch-size", 2),
        ("g33-bs", 2),
        ("samples", None),
        ("draws", 5000),
    ):
        p.add_argument("--" + name, type=int, default=default)
    a = p.parse_args(argv)
    if a.command not in ("imports", "test") and not a.variant:
        p.error("--variant a or --variant ab is required")
    if a.command != "train" and a.resume:
        p.error("--resume is for train")
    if a.skip_corrupt_gt and a.command not in ("train", "check"):
        p.error("--skip-corrupt-gt is only for the training split in train/check")
    if (
        a.test_cd
        and a.command != "diagnose"
        and not (a.command == "check" and a.gt_dino)
    ):
        p.error("--test-cd is for diagnose or check with --gt-dino")
    if a.command not in ("evaluate", "diagnose") and (
        a.save_features or a.split == "val" or (a.gt_dino and a.command != "check")
    ):
        p.error(
            "Use evaluate or diagnose for --save-features, --split val and test DINO, or check --gt-dino for validation"
        )
    return a


def imports(cd):
    import inspect

    for name in (
        "numpy",
        "torch",
        "torchvision",
        "timm",
        "omegaconf",
        "preprocess",
        "train.model",
        "train.roi_masks",
        "roi18.inputs",
        "roi18.model",
        "roi18.targets",
        "roi18.metrics",
        "roi18.stats",
        "roi18.inference",
        "roi18.engine",
    ):
        module = importlib.import_module(name)
        print(f"[OK] {name} {getattr(module, '__version__', '')} {module.__file__}")
    from timm.models.vision_transformer import Block
    import torch

    if not callable(Block) or not {"weights_only", "mmap"} <= set(
        inspect.signature(torch.load).parameters
    ):
        raise ImportError("Check torch >= 2.1 and timm.models.vision_transformer.Block")
    if cd:
        from roi18.targets import dependencies

        print("[OK] CD", dependencies())


def path(value):
    return Path(value).expanduser().resolve() if value else None


def configure(a):
    import torch
    from omegaconf import OmegaConf
    from train.model import EncoderConfig
    from preprocess import is_component

    y = OmegaConf.load(path(a.config))
    paths = y.get("paths") or {}
    g = y.get("g33") or {}
    work = path(paths.get("workspace") or "~/fmri_prism_work")
    outputs = path(paths.get("outputs")) or work / "outputs"
    targets = path(paths.get("targets")) or work / "shape_targets"
    a.name = "v18" + a.variant
    a.out = path(a.out) or outputs / "roi_prism_v18" / a.name
    scoring = a.command in ("evaluate", "diagnose")
    saved = {}
    a.fixed_cd_exclusions = None
    if scoring or a.resume:
        file = a.out / "manifest.json"
        if not file.is_file():
            raise FileNotFoundError(
                f"Missing V18 manifest: {file}. Use the exact training --out."
            )
        meta = json.loads(file.read_text())
        if meta.get("schema") != "roi18.1" or meta["settings"]["variant"] != a.variant:
            raise ValueError(f"Wrong V18 variant or schema in {file}")
        saved = meta["settings"]
        if a.resume:
            # Maintain the exact original training task even if GT was restored.
            a.fixed_cd_exclusions = tuple(meta.get("cd_excluded_keys", ()))
    a.subjects = (
        [v.strip() for v in a.subs.split(",")]
        if a.subs
        else saved.get("subjects", ["sub-0001", "sub-0006", "sub-0007"])
    )
    if (
        not a.subjects
        or len(a.subjects) != len(set(a.subjects))
        or any(not is_component(s) or s == "MEAN" for s in a.subjects)
    ):
        raise ValueError("Invalid --subs")
    for name, default in dict(
        seed=42,
        width=128,
        bs=3 * len(a.subjects),
        accum=1,
        sync_every=100,
        save_every=500,
        lr=1e-4,
        teacher="cd",
        samples=2048,
        val_per_class=0,
        layers=[8, 16, 24],
        bf16=False,
    ).items():
        if getattr(a, name) is None:
            setattr(a, name, saved.get(name, default))
    if a.bs != 3 * len(a.subjects):
        raise ValueError(
            "Use --bs = 3 x subjects, e.g. 9 for 3 subjects. Use --accum for larger batches."
        )
    if a.skip_corrupt_gt and a.teacher != "cd":
        raise ValueError("--skip-corrupt-gt requires --teacher cd")
    if (
        a.width % 4
        or not 4 <= a.width <= 1024
        or not 0 <= a.seed < 2**32
        or not 0 < a.lr <= 1
    ):
        raise ValueError("Check width (4..1024 multiple of 4), seed and lr")
    if (
        min(
            a.steps,
            a.accum,
            a.sync_every,
            a.save_every,
            a.log_every,
            a.g33_bs,
            a.batch_size,
            a.draws,
        )
        < 1
        or a.samples < 4
        or a.val_per_class < 0
        or a.val_per_class == 1
    ):
        raise ValueError("Check counts, val-per-class must be zero or >=2, samples >=4")
    a.data_root = (
        path(a.data_root or saved.get("data_root") or paths.get("data"))
        or work / "fMRI-Shape"
    )
    a.cache_dir = path(a.cache_dir or saved.get("cache_dir")) or outputs / "v18_cache"
    a.dino = path(a.dino or saved.get("dino") or g.get("dino")) or targets / "dino"
    a.gt_mesh = (
        path(a.gt_mesh or saved.get("gt_mesh") or paths.get("gt_mesh"))
        or work / "ShapeNetCore"
    )
    a.gt_dino = path(a.gt_dino)
    if scoring or (a.command == "check" and a.gt_dino):
        if a.split == "val":
            if a.gt_dino or not a.val_per_class:
                raise ValueError(
                    "Validation needs a trained --val-per-class split. Omit --gt-dino."
                )
            a.gt_dino = a.dino
        elif not a.gt_dino or a.gt_dino == a.dino:
            raise ValueError(
                "Pass a separate --gt-dino test folder with existing UID.npy files"
            )
    if not (a.atlas_dir or a.roi_masks):
        a.atlas_dir = saved.get("atlas_dir") if saved else g.get("atlas_dir")
        a.roi_masks = saved.get("roi_masks") if saved else g.get("roi_masks")
    if a.atlas_dir and a.roi_masks:
        raise ValueError("Select one source via --atlas-dir or --roi-masks")
    a.atlas_dir = path(a.atlas_dir)
    a.roi_masks = None if a.atlas_dir else path(a.roi_masks) or outputs / "roi_masks"
    a.tau = saved.get("tau", float(g.get("mask_tau", 1.0)))
    if saved and not a.g33_encoder:
        a.encoders = {s: path(v) for s, v in saved["encoders"].items()}
    else:
        pattern = a.g33_encoder or g.get("encoder")
        if not pattern:
            if paths.get("encoder") and paths.get("encoders"):
                raise ValueError("Choose paths.encoder or paths.encoders")
            pattern = (
                Path(paths.encoders) / "sub{number}_encoder.pt"
                if paths.get("encoders")
                else paths.get("encoder")
                or paths.get("default_encoder")
                or work / "weights/ukb_encoder.pt"
            )
        a.encoders = {
            s: path(str(pattern).replace("{subject}", s).replace("{number}", s[-2:]))
            for s in a.subjects
        }
    cfg = OmegaConf.select(y, "model.params.fmri_encoder_config")
    a.encoder_config = asdict(EncoderConfig())
    if cfg is not None:
        a.encoder_config.update(OmegaConf.to_container(cfg, resolve=True))
    a.encoder_config["image_size"] = list(a.encoder_config["image_size"])
    for dst in (a.out, a.cache_dir):
        for src in (
            a.dino,
            a.gt_dino,
            a.gt_mesh,
            a.data_root,
            a.atlas_dir,
            a.roi_masks,
        ):
            if src is not None and dst.is_relative_to(src):
                raise ValueError(f"Output must be outside inputs {src}")
    if a.out.is_relative_to(a.cache_dir) or a.cache_dir.is_relative_to(a.out):
        raise ValueError("Use separate --cache-dir and --out directories")
    a.device = torch.device(
        a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if a.device.type == "cuda":
        if not 0 <= a.gpu < torch.cuda.device_count():
            raise ValueError(f"CUDA device {a.gpu} unavailable")
        torch.cuda.set_device(a.gpu)
        a.device = torch.device("cuda", a.gpu)
    if a.bf16 and (a.device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("This run requests --bf16. Use a BF16-capable CUDA device.")
    names = "variant subjects layers width seed bs accum save_every sync_every lr samples teacher val_per_class data_root dino gt_mesh cache_dir encoders encoder_config atlas_dir roi_masks tau bf16"
    a.settings = json.loads(
        json.dumps(
            {k: getattr(a, k) for k in names.split()}, default=str, allow_nan=False
        )
    )
    if saved and saved != a.settings:
        diff = [k for k in a.settings if saved.get(k) != a.settings[k]]
        raise ValueError(f"Training settings mismatch: {diff}. Use the original run.")
    return a


def main(argv=None):
    a = parse(argv)
    if a.command == "imports":
        return imports(a.teacher != "dino")
    if a.command == "test":
        import unittest
        import torch

        torch.set_num_threads(min(torch.get_num_threads(), 4))
        suite = unittest.defaultTestLoader.discover(
            str(ROOT / "test"), pattern="test_v18*.py"
        )
        if not suite.countTestCases():
            raise ValueError("V18 tests missing. Install test/test_v18*.py")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        if not result.wasSuccessful():
            raise SystemExit(1)
        return
    a = configure(a)
    print(
        f"[V18] {a.command} {a.name} | out={a.out} | device={a.device} | teacher={a.teacher} | layers={a.layers}",
        flush=True,
    )
    if a.command == "check":
        imports(a.teacher == "cd" or a.test_cd)
    from roi18.engine import dispatch

    return dispatch(a)


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, ValueError, KeyError) as exc:
        print(f"[V18 ERROR] {exc}", file=sys.stderr)
        raise SystemExit(2)
