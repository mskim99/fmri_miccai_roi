"""Orchestrate isolated stages. No evaluation command imports this module."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

from train.run_io import (
    ISOLATED_VARIANTS,
    SEMANTIC_LABELS,
    V146_VARIANTS,
    V147_VARIANTS,
    V148_VARIANTS,
    DIRECT_VARIANTS,
    V1410_VARIANTS,
    PATCH_VARIANTS,
    VARIANTS,
    check_decoder_run,
    fingerprint,
    log_line,
    read_json,
    record_run,
    run_path,
)

CHAIN = "g33-v4-a12"
STAGES = ("g33", "v4", "v4-predict", "gen", "a12")
EXTERNAL = {"gen", "a12", "render", "check-trellis"}
BASE = Path(__file__).resolve().parents[1]


def run_dir(args, subject):
    return run_path(args.out, subject, args.variant, args.steps, args.drop_roi, limit=args.limit)


def validate_training(a):
    """Check the experiment before preprocessing and when called as a library."""
    if a.variant not in VARIANTS:
        raise ValueError(f"Choose --variant from {VARIANTS}")
    if min(a.steps, a.bs, a.accum, a.log_every) < 1 or min(a.val_every, a.save_every) < 0:
        raise ValueError("Invalid training size or interval")
    if not 0 <= a.seed < 2**32:
        raise ValueError("Choose a seed in [0, 2**32)")
    if a.decoder_width < 2 or a.adapter_dim < 1:
        raise ValueError("Expected decoder_width >= 2 and adapter_dim >= 1")
    base_steps = getattr(a, "base_steps", None)
    base_path = getattr(a, "base_checkpoint", None)
    if base_steps is not None or base_path is not None:
        if a.variant != "v1411ab" or (base_steps is not None and base_path is not None):
            raise ValueError("Only v1411ab accepts one of --base-steps or --base-checkpoint.")
        if base_steps is not None and base_steps < 1:
            raise ValueError("Use a positive --base-steps to train the v149a3 base.")
    weights = (a.dino_weight, a.global_weight, a.residual_weight)
    active = a.dino_weight and (a.global_weight or a.residual_weight)
    if not active or not 0 < a.sem_weight < math.inf:
        raise ValueError(f"{SEMANTIC_LABELS[a.variant]} needs both semantic and DINO objectives.")
    if a.variant in DIRECT_VARIANTS:
        if getattr(a, "clip_rank", None) is not None:
            raise ValueError(
                f"Omit --clip-rank for {a.variant}. It uses frozen CLIP prototypes only."
            )
    elif type(a.clip_rank) is not int or a.clip_rank < 1:
        raise ValueError("Use a positive integer --clip-rank.")
    if not 0 < a.logit_scale < math.inf:
        raise ValueError("Use a positive finite logit_scale")
    if not all(math.isfinite(w) and w >= 0 for w in weights):
        raise ValueError("Use nonnegative finite weights")
    if a.variant in (*V147_VARIANTS, *V148_VARIANTS, *PATCH_VARIANTS) and not a.residual_weight:
        raise ValueError(f"{SEMANTIC_LABELS[a.variant]} requires a positive --residual-weight.")
    if getattr(a, "paired", False) and a.bs % 2:
        raise ValueError("Paired training needs an even --bs, e.g. --bs 6 --accum 4.")
    if a.variant == "v146abc" and not getattr(a, "paired", False):
        raise ValueError("v146abc requires --paired for the within-category objective.")
    if not 0 < a.decoder_lr < math.inf:
        raise ValueError("Use a positive finite decoder_lr")


def make_plan(a):
    if a.command == CHAIN:
        stages = STAGES[STAGES.index(a.from_stage) : STAGES.index(a.to_stage) + 1]
        if not stages:
            raise ValueError("--from-stage must precede or equal --to-stage")
        if (a.drop_roi or a.limit) and not set(stages).intersection({"v4-predict", "gen", "a12"}):
            raise ValueError("ROI removal and --limit apply to test predictions only.")
        if a.from_stage == "gen":
            stages = ("v4-predict", *stages)
    else:
        stages = (a.command,)
    result = []
    for name in stages:
        if name == "v4":
            result.append("dino")
        result.append(name)
    return result


def _show(a, plan):
    log_line(" → ".join(plan))
    if hasattr(a, "out"):
        log_line(f"output = {a.out}")
    if "g33" in plan:
        bank = "local"
        if a.variant in ISOLATED_VARIANTS:
            bank = "verify/resume this run's" if a.resume else "build a fresh"
        log_line(
            f"G33 | {bank} Bank | peers {a.peers} | masks {a.atlas_dir or a.roi_masks} | hold={a.hold:g}"
        )
        if a.variant in PATCH_VARIANTS:
            log_line(
                "[G33] ROI patch mean + ROI CLS + packed ViT patch tokens (fp16, original positions)"
            )
        for sub, path in a.encoders.items():
            log_line(f"{sub} | {path}")
    if "dino" in plan:
        log_line(f"DINO | {a.dino} | {'read only' if a.dino_read_only else 'fill missing'}")
    if "v4" in plan:
        log_line(
            f"{SEMANTIC_LABELS[a.variant]} | decoder width {a.decoder_width} | "
            f"paired={a.paired} | hold={a.hold:g} | detail={a.variant in V146_VARIANTS} | "
            f"direction={a.variant == 'v146abc'}"
        )
        if a.variant in V147_VARIANTS:
            slots = 6 if a.variant == "v147ab" else 0
            log_line(
                f"[V4] Last patch block | 6 ROI tokens + {slots} instance tokens | V14-5A profile"
            )
        if a.variant in V148_VARIANTS:
            fusion = "middle + final" if a.variant == "v148ab" else "off"
            log_line(
                f"[V4] V14-5A profile | 6 instance tokens | 8x8 spatial alignment | patch fusion={fusion}"
            )
        if a.variant in DIRECT_VARIANTS:
            source = "ROI patch means" if a.variant == "v149a2" else "per-ROI ViT CLS"
            log_line(f"[V4] Semantic | {source} → ROI mean → L2 → linear projection → L2")
            if a.variant == "v1411a":
                log_line("[V4] V14-11A | spatially centered ViT update before the final exchange")
            elif a.variant == "v1411ab":
                base = a.out / a.variant
                if a.resume and (base / "state_latest.pt").is_file():
                    source = "resume frozen base from AB state"
                elif getattr(a, "base_checkpoint", None):
                    source = f"weights from {a.base_checkpoint}"
                else:
                    nbase = getattr(a, "base_steps", None) or a.steps
                    source = f"fit in-run v149a3 first, {nbase:,} additional steps"
                log_line(f"[V4] V14-11A+B | {source} | frozen base + centered residual decoder")
            elif a.variant in V1410_VARIANTS:
                location = (
                    "late spatial refinement" if a.variant == "v1410ab" else "early ROI fusion"
                )
                log_line(f"[V4] ViT patch cross-attention | Profile: {location}")
            else:
                log_line("[V4] V14-5A global/patch decoder")
            log_line(f"CLIP | {a.clip_model} | {a.clip_pretrained} | frozen text prototypes only")
        else:
            log_line(
                f"CLIP text | {a.clip_model} | {a.clip_pretrained} | Q/V LoRA rank {a.clip_rank}"
            )
        total = a.bs * a.accum * a.steps
        n, r = divmod(total, len(a.subs))
        shown = f"{n:,}–{n + 1:,}" if r else f"{n:,}"
        log_line(
            f"V4 {a.variant.upper()} | {a.device} | {a.steps:,} steps × {a.bs} × {a.accum} | {len(a.subs)} subjects | {shown} samples/subject | save {a.save_every}"
        )
    if any(s in plan for s in ("v4-predict", "gen", "a12")):
        for sub in a.subs:
            log_line(f"{sub} | {run_dir(a, sub)}")
    if needs_trellis(a, plan):
        log_line(f"TRELLIS environment | {a.trellis_python or sys.executable} | GPU {a.gpu}")


def needs_trellis(a, plan):
    return bool(EXTERNAL.intersection(plan))


def _worker_env(a, stage):
    env = os.environ.copy()
    python = sys.executable
    if stage in EXTERNAL:
        python = a.trellis_python or python
        visible = env.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            devices = visible.split(",")
            if a.gpu >= len(devices) or devices[a.gpu].strip() in ("", "-1"):
                raise ValueError(f"--gpu {a.gpu} not visible in CUDA_VISIBLE_DEVICES={visible}")
            env["CUDA_VISIBLE_DEVICES"] = devices[a.gpu].strip()
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    env["PYTHONPATH"] = str(BASE) + os.pathsep + env.get("PYTHONPATH", "")
    return python, env


def execute(a, plan):
    if getattr(a, "variant", None) in PATCH_VARIANTS and any(
        stage in plan for stage in ("g33", "v4", "v4-predict")
    ):
        # Fail before building the Bank if a partial overlay is missing the decoder.
        required = ["g33_encoder", "g33_bank", "g33_feat", "roi_layers", "roi_masks", "model"]
        if "v4" in plan or "v4-predict" in plan:
            required += [
                "semantic_decoder",
                "v4_decoder",
                "roi_bank",
                "clip_block",
                "patch_refinement",
            ]
        if "v4" in plan:
            required += ["v4_train", "v4_sampling"]
            if a.variant == "v1411ab":
                required += ["v1411_base", "v4_predict"]
        if "v4-predict" in plan:
            required.append("v4_predict")
        missing = [
            f"train/{name}.py" for name in required if not (BASE / "train" / f"{name}.py").is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Incomplete {SEMANTIC_LABELS[a.variant]} installation. Restore "
                + ", ".join(missing)
            )
    _show(a, plan)
    if a.dry_run:
        return
    if plan == ["test"]:
        subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-v"], cwd=BASE, check=True
        )
        return
    if "v4" in plan:
        check_decoder_run(a.out / a.variant)
        if a.variant == "v1411ab":
            from train.v1411_base import base_plan

            base_plan(a)  # Reject missing or incompatible source files before the first ViT scan.
        if "g33" not in plan and not (a.out / "roi_bank/ready.json").is_file():
            raise FileNotFoundError(f"Run g33 before v4 in {a.out}")
        if "g33" not in plan and a.variant in ISOLATED_VARIANTS:
            bank = read_json(a.out / "roi_bank/manifest.json")
            if bank.get("variant") != a.variant or bank.get("run_root") != str(a.out.resolve()):
                raise ValueError(f"Build a new {a.variant} G33 Bank with a fresh --out.")
        if (a.out / a.variant / "state_latest.pt").exists() and not a.resume:
            raise FileExistsError("Existing training state. Use --resume or a separate --out.")
        if getattr(a, "paired", False):
            # Reject unpairable splits before the first ViT batch is run.
            from preprocess import SYN, read_keys
            from train.g33_feat import split_keys
            from train.v4_sampling import CategoryPairSampler

            keys = read_keys(a.data_root, "train")
            fit, _ = split_keys(keys, a.hold)
            by_uid = {k.split("/")[1]: SYN.index(k.split("/")[0]) for k in keys}
            CategoryPairSampler(len(a.subs), [by_uid[uid] for uid in fit], a.seed)
    # Isolate the vision teachers from the trainer. Each child releases its full
    # CUDA context before the next model is loaded, including on a single GPU.
    for stage in plan:
        python, env = _worker_env(a, stage)
        log_line(f"[START] {stage}")
        subprocess.run(
            [str(python), "-B", "-u", "-m", "train.pipeline", stage],
            input=json.dumps(vars(a), default=str),
            text=True,
            check=True,
            env=env,
        )
        log_line(f"[DONE] {stage}")


def _restore_args(payload):
    a = Namespace(**payload)
    for name in (
        "data_root",
        "targets",
        "frames",
        "out",
        "bank_dir",
        "base_checkpoint",
        "atlas_dir",
        "roi_masks",
        "dino",
        "glb",
        "trellis_repo",
    ):
        if getattr(a, name, None):
            setattr(a, name, Path(getattr(a, name)))
    if hasattr(a, "encoders"):
        a.encoders = {k: Path(p) for k, p in a.encoders.items()}
    return a


def _dino(a):
    from preprocess import _exclude_test, read_keys
    from train.g33_feat import _valid_token

    # Keep the same read-only guarantee when invoked directly as a worker.
    read_only = getattr(a, "variant", None) in ISOLATED_VARIANTS or getattr(
        a, "dino_read_only", False
    )
    train = [k.split("/")[1] for k in read_keys(a.data_root, "train")]
    _exclude_test(a.data_root, train)
    recipe = a.dino / "roi_prism_dino.json"
    settings = dict(
        encoder="dinov2_vitl14_reg", view=a.view, threshold=a.thr, source=str(a.frames.resolve())
    )
    if recipe.exists() and read_json(recipe) != settings:
        raise ValueError(
            f"DINO preprocessing changed in {a.dino}. Choose a fresh --dino directory."
        )
    missing = []
    for uid in train:
        path = a.dino / f"{uid}.npy"
        if path.exists() and not _valid_token(path):
            raise ValueError(
                f"Incompatible DINO file {path}. Preserve the existing cache and supply a new --dino directory."
            )
        if not path.exists():
            missing.append(uid)
    log_line(f"[DINO] {len(train) - len(missing)}/{len(train)} ready | {len(missing)} missing")
    if read_only and missing:
        raise FileNotFoundError(
            f"Read-only DINO cache is missing {len(missing)} training UIDs. "
            f"First missing file: {a.dino / (missing[0] + '.npy')}. Check --dino."
        )
    if not recipe.exists() and any(a.dino.glob("*.npy")):
        log_line(
            "[DINO] 기존 캐시의 크기와 유한값을 검증했습니다. 원본 뷰와 임계값은 기존 설정을 확인하세요."
        )
    elif not recipe.exists() and not read_only:
        from train.run_io import write_report

        write_report(recipe, settings)
    if missing:
        from inference import run_dinov2

        with TemporaryDirectory() as d:
            names = Path(d) / "uids.txt"
            names.write_text("\n".join(missing) + "\n", encoding="utf-8")
            for uid in missing:
                path = a.frames / uid / f"{a.view}.png"
                if not path.is_file():
                    raise FileNotFoundError(f"Missing frame {path}. Run frames first.")
            run_dinov2(Namespace(**dict(vars(a), uid_list=names, out=a.dino, limit=0)))


def _generate(a):
    from inference import generate_base, generation_pipeline
    from preprocess import read_keys
    from train.v4_predict import verify_predictions

    weights = a.out / a.variant / f"decoder_{a.steps}.pt"
    get_pipeline = generation_pipeline(Namespace(**dict(vars(a), weights=weights)))
    uids = [k.split("/")[1] for k in read_keys(a.data_root, "test")][: a.limit or None]
    for sub in a.subs:
        run = run_dir(a, sub)
        folder = run / "gen"
        pred = run / "pred"
        verify_predictions(pred, weights, uids)
        tokens = pred / "tokens"
        manifest = dict(
            uids=uids,
            variant=a.variant,
            subject=sub,
            step=a.steps,
            drop_roi=a.drop_roi,
            model=a.model,
            seed=a.gen_seed,
            simplify=a.simplify,
            texture_size=a.texture_size,
            decoder=fingerprint([weights]),
            tokens=fingerprint(tokens / f"{u}.npy" for u in uids),
        )
        record_run(folder, manifest)
        names = folder / "uids.txt"
        names.write_text("\n".join(uids) + "\n", encoding="utf-8")
        generate_base(
            Namespace(
                **dict(
                    vars(a),
                    weights=weights,
                    pred=tokens,
                    out=folder / "meshes",
                    gen_names=names,
                    seed=a.gen_seed,
                )
            ),
            get_pipeline=get_pipeline,
        )


def _correct(a):
    from preprocess import read_keys, read_uids
    from train.generation import run_a12

    expected = [k.split("/")[1] for k in read_keys(a.data_root, "test")][: a.limit or None]
    train_manifest = a.out / a.variant / "manifest.json"
    if train_manifest.is_file() and read_json(train_manifest)["hold"] != a.hold:
        raise ValueError("A12 must use the original training --hold.")
    for sub in a.subs:
        run = run_dir(a, sub)
        if read_uids(run / "gen/uids.txt") != expected:
            raise ValueError(f"Incomplete or reordered generation inputs in {run}")
        run_a12(
            Namespace(**dict(vars(a), **a.a12, views=6, glb=run / "gen/meshes", out=run / "a12"))
        )


def _worker(stage, a):
    if stage == "g33":
        import torch
        from omegaconf import OmegaConf

        from train.g33_bank import run_g33

        if a.device.startswith("cuda:") and torch.cuda.is_available():
            torch.cuda.set_device(torch.device(a.device))
        a.encoder_config = OmegaConf.create(a.encoder_config)
        a.bs = a.g33_bs
        run_g33(a)
    elif stage == "dino":
        _dino(a)
    elif stage == "v4":
        from train.v4_train import train

        train(a)
    elif stage == "v4-predict":
        from train.v4_predict import predict

        predict(a)
    elif stage == "gen":
        _generate(a)
    elif stage == "a12":
        _correct(a)
    elif stage == "render":
        from evaluate import render_views

        render_views(a)
    elif stage == "check-trellis":
        from inference import check_trellis

        check_trellis(a)
    elif stage == "frames":
        from preprocess import prepare_frames

        prepare_frames(
            a.data_root, a.targets, workers=a.workers, eval_views=a.eval_views, limit=a.limit
        )
    else:
        raise ValueError(f"Unknown stage {stage}")


if __name__ == "__main__":
    try:
        _worker(sys.argv[1], _restore_args(json.load(sys.stdin)))
    except (OSError, ValueError) as error:
        sys.exit(f"[{sys.argv[1]}] {error}")
