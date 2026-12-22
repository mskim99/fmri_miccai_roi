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
    VARIANTS,
    check_decoder_run,
    fingerprint,
    log_line,
    read_json,
    record_run,
    run_path,
)

CHAIN = "g33-v4-a12"
STAGES = ("g33", "v4", "gen", "a12")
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
    weights = (a.dino_weight, a.global_weight, a.residual_weight)
    active = a.dino_weight and (a.global_weight or a.residual_weight)
    if a.variant == "v144b":
        if not active or not 0 < a.sem_weight < math.inf:
            raise ValueError("V14-4B needs both semantic and DINO objectives.")
        if type(a.clip_rank) is not int or a.clip_rank < 1:
            raise ValueError("V14-4B needs a positive integer --clip-rank.")
    elif a.variant != "c2":
        weights += (a.sem_weight, a.app_weight)
        active = active or a.sem_weight or a.app_weight or a.variant == "cd"
    if a.variant != "c2" and not 0 < a.logit_scale < math.inf:
        raise ValueError("Use a positive finite logit_scale")
    if not active or not all(math.isfinite(w) and w >= 0 for w in weights):
        raise ValueError("Use nonnegative finite weights and at least one active objective")
    if not 0 < a.decoder_lr < math.inf:
        raise ValueError("Use a positive finite decoder_lr")
    if a.variant == "v143":
        if (
            type(a.branch_steps) is not int
            or type(a.geometry_steps) is not int
            or a.branch_steps < 1
            or a.geometry_steps < 1
            or a.steps <= a.branch_steps + a.geometry_steps
        ):
            raise ValueError(
                "V14-3 needs --branch-steps >= 1, --geometry-steps >= 1 and at least one "
                "joint step. For a three-step smoke test, use --branch-steps 1 "
                "--geometry-steps 1 --steps 3."
            )
        if any(type(r) is not int or r < 1 for r in (a.clip_rank, a.decoder_rank)):
            raise ValueError("Use positive integer --clip-rank and --decoder-rank.")
        if a.decoder_rank > a.decoder_width:
            raise ValueError("V14-3 requires --decoder-rank <= --decoder-width.")
        if not (a.sem_weight or a.app_weight):
            raise ValueError("V14-3 needs an active CLIP objective during branch training.")
        if not (a.dino_weight and (a.global_weight or a.residual_weight)):
            raise ValueError("V14-3 needs an active DINO objective during geometry training.")
    if a.variant == "cd":
        if not all(0 < x < math.inf for x in (a.flow_lr, a.rank, a.alpha, a.flow_weight)):
            raise ValueError(
                "Use positive flow_lr, rank, alpha and flow_weight. Choose --variant c or c2 to skip D."
            )
        if not 0 <= a.tok_noise < math.inf or not 0 <= a.p_uncond <= 1:
            raise ValueError("Expected tok_noise >= 0 and 0 <= p_uncond <= 1")


def make_plan(a):
    if a.command == "clip" and getattr(a, "variant", None) == "v144b":
        raise ValueError("V14-4B builds text prototypes inside v4. Skip the clip image stage.")
    if a.command == CHAIN:
        stages = STAGES[STAGES.index(a.from_stage) : STAGES.index(a.to_stage) + 1]
        if not stages:
            raise ValueError("--from-stage must precede or equal --to-stage")
        if (a.drop_roi or a.limit) and "gen" not in stages and "a12" not in stages:
            raise ValueError("ROI removal and --limit apply to test predictions only.")
    else:
        stages = [a.command]
    result = []
    if (
        "g33" not in stages
        and ("v4" in stages or "v4-predict" in stages or "gen" in stages)
        and getattr(a, "reuse_g33", None)
    ):
        result.append("g33")
    for name in stages:
        if name == "v4":
            if a.variant not in ("c2", "v144b"):
                result.append("clip")
            result.append("dino")
            if a.variant == "cd":
                result.append("shapes")
        if name == "gen" and a.command == CHAIN:
            result.append("v4-predict")
        result.append(name)
    return result


def _show(a, plan):
    log_line(" → ".join(plan))
    if hasattr(a, "out"):
        log_line(f"output = {a.out}")
    if "g33" in plan and a.reuse_g33:
        log_line(f"G33 | verify and copy {a.reuse_g33} | peers {a.peers} | no ViT")
    elif "g33" in plan:
        log_line(
            f"G33 | peers {a.peers} | masks {a.atlas_dir or a.roi_masks} | bank source {a.reuse_bank or 'local'}"
        )
        for sub, path in a.encoders.items():
            log_line(f"{sub} | {path}")
    if "clip" in plan:
        log_line(
            f"CLIP | {a.clip_model} | {a.clip_pretrained} | {a.frames} | source {a.reuse_clip or 'local'}"
        )
    if "dino" in plan:
        log_line(f"DINO | {a.dino} | {'read only' if a.dino_read_only else 'fill missing'}")
    if "shapes" in plan:
        log_line(
            f"Shapes | zgt {a.zgt or a.out / 'zgt'} | voxels {a.voxels} | GT {a.gt_mesh} | skip corrupt OBJ {a.skip_corrupt_obj}"
        )
    if "v4" in plan:
        if a.variant == "v144b":
            log_line(
                f"V14-4B | joint training 1–{a.steps:,} | ROI + semantic FiLM + DINO | "
                f"width {a.decoder_width} | no appearance or flow"
            )
            log_line(
                f"CLIP text | {a.clip_model} | {a.clip_pretrained} | Q/V LoRA rank {a.clip_rank}"
            )
        elif a.variant == "v143":
            joint = a.steps - a.branch_steps - a.geometry_steps
            log_line(
                f"V14-3 | new decoder, no previous run required | width {a.decoder_width} | "
                f"CLIP rank {a.clip_rank} | decoder rank {a.decoder_rank}"
            )
            log_line(
                f"V14-3 | branches {a.branch_steps} → geometry {a.geometry_steps} → joint {joint}"
            )
        else:
            log_line(
                f"V14 | ROI content + profile | 2 global-local blocks | width {a.decoder_width}"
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


def _external(a, stage):
    return stage in EXTERNAL or stage == "shapes" or (stage == "v4" and a.variant == "cd")


def needs_trellis(a, plan):
    return any(_external(a, stage) for stage in plan)


def _worker_env(a, stage):
    env = os.environ.copy()
    python = sys.executable
    if _external(a, stage):
        python = a.trellis_python or python
    if stage in EXTERNAL or (_external(a, stage) and a.device != "cpu"):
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
    _show(a, plan)
    if a.dry_run:
        return
    if plan == ["test"]:
        subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", "test", "-v"],
            cwd=BASE,
            check=True,
        )
        return
    if "v4" in plan:
        check_decoder_run(a.out / a.variant)
        if "g33" not in plan and not (a.out / "roi_bank/ready.json").is_file():
            raise FileNotFoundError(f"Run g33 before v4 in {a.out}")
        if (a.out / a.variant / "state_latest.pt").exists() and not a.resume:
            raise FileExistsError("Existing training state. Use --resume or a separate --out.")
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
        "atlas_dir",
        "roi_masks",
        "dino",
        "glb",
        "reuse_g33",
        "reuse_v12",
        "reuse_bank",
        "reuse_clip",
        "zgt",
        "voxels",
        "gt_mesh",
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
    if getattr(a, "dino_read_only", False) and missing:
        raise FileNotFoundError(
            f"Read-only DINO cache is missing {len(missing)} training UIDs. "
            f"First missing file: {a.dino / (missing[0] + '.npy')}. Check --dino."
        )
    if not recipe.exists() and any(a.dino.glob("*.npy")):
        log_line(
            "[DINO] 기존 캐시의 크기와 유한값을 검증했습니다. 원본 뷰와 임계값은 기존 설정을 확인하세요."
        )
    elif not recipe.exists() and not getattr(a, "dino_read_only", False):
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
    if stage in ("shapes", "v4") and _external(a, stage) and a.device != "cpu":
        # The TRELLIS worker sees just one device after CUDA_VISIBLE_DEVICES.
        a.device = "cuda:0"
    if stage == "g33":
        if getattr(a, "reuse_g33", None):
            from train.g33_bank import reuse_g33

            return reuse_g33(a, a.reuse_g33)

        import torch
        from omegaconf import OmegaConf

        from train.g33_bank import run_g33

        if a.device.startswith("cuda:") and torch.cuda.is_available():
            torch.cuda.set_device(torch.device(a.device))
        a.encoder_config = OmegaConf.create(a.encoder_config)
        a.bs = a.g33_bs
        run_g33(a)
    elif stage == "clip":
        from train.clip_targets import prepare_clip

        prepare_clip(a)
    elif stage == "dino":
        _dino(a)
    elif stage == "shapes":
        from train.shape_targets import prepare_shapes

        prepare_shapes(a)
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
