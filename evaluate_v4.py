#!/usr/bin/env python3
"""Score saved V14-4B, V14-3, C+D, C, C-2, Method A or individual/shared V4 results independently.

    python evaluate_v4.py --mode v144b --stage both --render-missing
    python evaluate_v4.py --mode v143 --stage both --render-missing
    python evaluate_v4.py --mode cd --stage raw --check-files
    python evaluate_v4.py --mode cd --stage both --render-missing
    python evaluate_v4.py --mode c --drop-roi V1
    python evaluate_v4.py --mode c2 --stage both --basic
    python evaluate_v4.py --root /path/to/v12 --mode method_a --steps 4000
    python evaluate_v4.py --root /path/to/v11 --mode shared --steps 4000

The evaluator reads the full ordered test split directly. Use --root to select
an experiment independently of the training configuration. Each new report
records its inputs and stores any newly rendered views in a separate folder.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import statistics
import subprocess
import sys
import zlib
from argparse import Namespace
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile

from train.run_io import VARIANTS, read_json, run_path

BASE = Path(__file__).resolve().parent
ROI_MODES = (*VARIANTS, "method_a")
MODES = (*ROI_MODES, "individual", "shared")


def options():
    from train.roi_masks import ROI_NAMES

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", type=Path, default=BASE / "mind3d_pp.yaml")
    p.add_argument(
        "--root", type=Path, help="Experiment root, corresponding to the training --out path"
    )
    p.add_argument("--subs", help="Comma-separated subjects. Defaults to the configured cohort.")
    p.add_argument(
        "--mode",
        "--v4-mode",
        choices=(*MODES, "auto"),
        default="auto",
        help="Auto selects the unique mode with generation outputs for all requested subjects.",
    )
    p.add_argument(
        "--drop-roi",
        type=str.upper,
        choices=ROI_NAMES,
        help="Score an ROI run generated with this region omitted.",
    )
    p.add_argument(
        "--steps", type=int, help="Checkpoint step. Defaults to the configured training length."
    )
    p.add_argument("--stage", choices=["final", "raw", "both"], default="final")
    p.add_argument(
        "--round",
        type=int,
        help="A12 round, default is the last completed round in summary.json",
    )
    p.add_argument("--gt-mesh", type=Path, help="ShapeNetCore root")
    p.add_argument("--gt-views", type=Path, help="GT frames root containing <uid>/0.png ... 5.png")
    p.add_argument("--device", choices=["cpu", "cuda"], help="Metric device, default from YAML")
    p.add_argument("--gpu", type=int, default=0, help="Visible GPU index for CUDA or rendering")
    p.add_argument("--fpd-checkpoint", type=Path, help="Local TreeGAN PointNet checkpoint")
    p.add_argument("--samples", type=int, default=2048)
    p.add_argument("--trials", type=int, default=100)
    p.add_argument(
        "--seed", type=int, default=42, help="Evaluation seed, independent of generation"
    )
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument(
        "--check-files",
        action="store_true",
        help="Validate inputs only. Never renders or scores.",
    )
    p.add_argument(
        "--verify-zip",
        action="store_true",
        help="Read the selected GT OBJ members and check CRC",
    )
    p.add_argument(
        "--render-missing",
        action="store_true",
        help="Render missing prediction view sets into this report",
    )
    p.add_argument(
        "--basic",
        action="store_true",
        help="Compute CD, EMD, PSNR and SSIM without learned models.",
    )
    p.add_argument("--reports", type=Path, help="Parent of new timestamped report directory")
    a = p.parse_args()
    if a.drop_roi and a.mode not in ("auto", *ROI_MODES):
        p.error(f"--drop-roi is only available for {', '.join(ROI_MODES)}.")
    if (a.steps is not None and a.steps <= 0) or a.samples < 2 or a.trials < 1:
        p.error("Use positive steps, at least 2 samples and at least 1 trial.")
    if min(a.seed, a.gpu, a.log_every) < 0 or (a.round is not None and a.round < 1):
        p.error("Invalid seed, GPU, log interval or A12 round.")
    return a


def training_path(root, sub, mode):
    if mode in ROI_MODES:
        return root / mode
    if mode == "shared":
        return root / "v4_shared"
    return root / sub / "v4"


def actual_mode(root, subs, step, requested, drop_roi=None):
    if requested != "auto":
        return requested
    missing = {
        m: [
            s for s in subs if not (run_path(root, s, m, step, drop_roi) / "gen/uids.txt").is_file()
        ]
        for m in (ROI_MODES if drop_roi else MODES)
    }
    found = [m for m, absent in missing.items() if not absent]
    if not found:
        partial = [
            f"{m} missing {', '.join(ss)}" for m, ss in missing.items() if len(ss) < len(subs)
        ]
        raise ValueError(
            f"No complete set of gen/uids.txt at step {step} in {root}. "
            + (". ".join(partial) + ". " if partial else "")
            + "Check --root, --steps, --subs and --drop-roi. Complete generation without --limit."
        )
    if len(found) > 1:
        raise ValueError(f"Multiple runs at step {step} in {root}. Select --mode from {found}.")
    return found[0]


def training_snapshot(train_dir, dst, step, sub, mode):
    # Keep the recorded step, even if state_latest.pt has since advanced.
    info = {"directory": str(train_dir), "step": step}
    dst.mkdir(parents=True, exist_ok=True)
    for filename in ("train_log.csv", "manifest.json", "val_uids.json"):
        src = train_dir / filename
        if src.is_file():
            shutil.copyfile(src, dst / filename)
    if (dst / "train_log.csv").is_file():
        with (dst / "train_log.csv").open(encoding="utf-8-sig", newline="") as f:
            row = next((r for r in csv.DictReader(f) if r["step"] == str(step)), None)
        if row:
            info["log_row"] = row
            info["seen"] = row.get("seen_" + sub)
    if (dst / "manifest.json").is_file():
        data = read_json(dst / "manifest.json")
        if mode == "individual" and data.get("bs") and data.get("accum"):
            info["nominal_samples"] = step * int(data["bs"]) * int(data["accum"])
    return info


def generation_metadata(run, sub, mode, step, uids, drop_roi=None):
    """Match each predicted condition to its generation run before scoring."""
    gen_path, pred_path = run / "gen/manifest.json", run / "pred/manifest.json"
    roi = mode in ROI_MODES
    if roi:
        for path in (gen_path, pred_path):
            if not path.is_file():
                raise ValueError(f"Missing {path}. Check the prediction and generation exports.")
    gen = read_json(gen_path) if gen_path.is_file() else {}
    if gen.get("uids", uids) != uids:
        raise ValueError(f"Test order mismatch in {gen_path}")
    if roi:
        required = ("uids", "model", "seed", "texture_size", "simplify", "decoder", "tokens")
        if any(k not in gen for k in required) or not gen["decoder"] or not gen["tokens"]:
            raise ValueError(f"Incomplete {mode} generation metadata in {gen_path}")
    if mode in VARIANTS:
        expected = dict(variant=mode, subject=sub, step=step, drop_roi=drop_roi)
        if any(k not in gen or gen[k] != v for k, v in expected.items()):
            raise ValueError(f"Inconsistent {mode} generation metadata in {gen_path}")
    if pred_path.is_file():
        pred = read_json(pred_path)
        if (
            pred.get("subject") != sub
            or pred.get("step") != step
            or pred.get("uids") != uids
            or pred.get("run", run.name) != run.name
            or pred.get("v4_mode", "individual") != mode
            or pred.get("drop_roi") != drop_roi
            or gen.get("drop_roi", drop_roi) != drop_roi
            or (roi and pred.get("decoder") != gen["decoder"])
            or (not roi and gen.get("ss_ft") and pred.get("ft_hash") != gen["ss_ft"])
        ):
            raise ValueError(f"Inconsistent prediction metadata in {pred_path}")
    return gen


def final_round(ext, manifest, uids, requested):
    """Require completed A12 outputs only when the user requested final scores."""
    from preprocess import read_uids

    path = ext / "summary.json"
    if not path.is_file():
        raise ValueError(
            f"Missing {path}. Check that mesh generation finished in {ext.parents[1] / 'gen/meshes'} "
            "and complete A12 for final results. To score existing uncorrected meshes, "
            "use --stage raw and add --render-missing if views are missing."
        )
    summary = read_json(path)
    entries = summary.get("rounds", [])
    if not entries or summary.get("n", len(uids)) != len(uids):
        raise ValueError(f"Incomplete A12 run in {ext}. Complete A12 or use --stage raw.")
    last = requested if requested is not None else int(entries[-1]["round"])
    if last < 1 or not any(x["round"] == last for x in entries):
        raise ValueError(
            f"No completed A12 round {last} in {ext}. Check --round or use --stage raw."
        )
    expected = manifest.get("iterations", last)
    if requested is None and last != expected:
        raise ValueError(
            f"A12 completed {last}/{expected} rounds in {ext}. Complete A12 or use --stage raw."
        )
    names = ext / "uids.txt"
    if names.is_file() and set(read_uids(names)) != set(uids):
        raise ValueError(f"A12 UID mismatch in {ext}")
    return last, entries


def check(evaluate, args, objects, verify_zip):
    with ExitStack() as stack:
        pairs, missing = evaluate.mesh_inputs(args, objects, stack)
        status = evaluate._check_inputs(args, objects, stack, (pairs, missing))
        if (
            args.pred_views.is_dir()
            and args.gt_views.is_dir()
            and args.pred_views.samefile(args.gt_views)
        ):
            raise ValueError("Prediction and ground truth views point to the same directory.")
        if verify_zip:
            failures = []
            for (_, gt), (_, uid) in zip(pairs, objects):
                if isinstance(gt, tuple):
                    archive, member = gt
                    try:
                        with archive.open(member) as stream:
                            while stream.read(1 << 20):
                                pass
                    except (BadZipFile, OSError, EOFError, RuntimeError, zlib.error) as exc:
                        failures.append(f"{uid} / {exc}")
            status["zip_errors"] = failures
            if failures:
                status["ok"] = False
    return status


def show_status(label, status):
    print(
        f"[{label}]",
        " ".join(
            f"{key}={status[key]['found']}/{status[key]['total']}"
            for key in ("pred_mesh", "gt_mesh", "pred_views", "gt_views")
        ),
        flush=True,
    )
    for key, item in status.items():
        if isinstance(item, dict) and item.get("missing"):
            print(f"  Missing {key} in {item['root']} / first: {item['missing'][0]}")
    if status.get("zip_errors"):
        print("  Unreadable test OBJ:", status["zip_errors"][0])


def aggregate(rows, metrics, stages):
    result = []
    for tag in stages:
        group = [r for r in rows if r["stage"] == tag]
        result.extend(group)
        mean = dict(stage=tag, subject="MEAN", objects=group[0]["objects"])
        for key in metrics:
            values = [r[key] for r in group]
            mean[key] = "Infinity" if "Infinity" in values else statistics.fmean(values)
        result.append(mean)
    return result


def main():
    a = options()
    if not all((BASE / f).is_file() for f in ("prism.py", "evaluate.py", "preprocess.py")):
        raise ValueError("Place evaluate_v4.py next to prism.py, evaluate.py and preprocess.py.")
    import evaluate
    import preprocess
    import prism
    from train.run_io import fingerprint, write_report

    cfg = prism.Settings(a.config)
    v, ev, paths = cfg.config.method_cd, cfg.config.evaluation, cfg.config.paths
    root = (a.root or cfg.output_root(a.mode)).expanduser().resolve()
    step = a.steps or int(v.steps)
    subs = [s.strip() for s in (a.subs or prism.csv_option(v.subjects)).split(",")]
    if not all(map(preprocess.is_component, subs)) or len(set(subs)) != len(subs):
        raise ValueError("Use distinct subject names.")
    mode = actual_mode(root, subs, step, a.mode, a.drop_roi)
    gt_mesh = a.gt_mesh or prism.optional_path(paths.gt_mesh)
    gt_views = a.gt_views or prism.optional_path(paths.gt_views)
    if not gt_mesh or not gt_views:
        raise ValueError("Set paths.gt_mesh and paths.gt_views or pass --gt-mesh and --gt-views.")
    gt_mesh = gt_mesh.expanduser().resolve()
    gt_views = gt_views.expanduser().resolve()
    device = a.device or str(ev.device)
    if device == "cuda":
        device = f"cuda:{a.gpu}"
    fpd = a.fpd_checkpoint or prism.optional_path(ev.get("fpd_checkpoint"))
    fpd = fpd.expanduser().resolve() if fpd and not a.basic else None
    keys = preprocess.read_keys(cfg.data, "test")
    objects = [tuple(k.split("/")) for k in keys]
    uids = [uid for _, uid in objects]
    train = {k.split("/")[1] for k in preprocess.read_keys(cfg.data, "train")}
    if train.intersection(uids):
        raise ValueError("Train and test UID lists overlap.")
    if not a.basic and len(objects) < 2:
        raise ValueError("Full evaluation requires at least two test objects.")
    stages = ["raw", "final"] if a.stage == "both" else [a.stage]
    metrics = [
        k
        for _, k, _ in evaluate.METRIC_COLUMNS
        if not a.basic or k in ("CD_x100", "EMD_x100", "PSNR", "SSIM")
    ]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    parent = (a.reports or root / "evaluation_v4").expanduser().resolve()
    kind = "check" if a.check_files else ("basic" if a.basic else "full")
    selection = f"{mode}_step_{step}" + (f"_drop_{a.drop_roi}" if a.drop_roi else "")
    dst = parent / f"{selection}_{kind}_{stamp}"
    dst.mkdir(parents=True, exist_ok=False)
    print(f"[REPORT] {dst}", flush=True)
    print(f"[V4] {selection}, test={len(objects)}, views=6, subjects={','.join(subs)}")
    metadata = dict(
        mode=mode,
        drop_roi=a.drop_roi,
        step=step,
        config=str(cfg.source),
        root=root,
        gt_mesh=gt_mesh,
        gt_views=gt_views,
        test=keys,
        subjects=subs,
        stages=stages,
        samples=a.samples,
        trials=a.trials,
        seed=a.seed,
        views=6,
        device=device,
        metrics=metrics,
        fpd_checkpoint=fpd,
        evaluator=fingerprint([BASE / "evaluate.py"]),
        tool=fingerprint([Path(__file__)]),
        config_digest=fingerprint([cfg.source]),
        rerender_settings=dict(
            views=6, res=int(cfg.config.rendering.res), elev=float(cfg.config.rendering.elev)
        ),
        generated={},
        training={},
        description="Subject mean. CD and EMD are already scaled by 100.",
    )
    jobs, checks, rounds, settings = [], {}, set(), set()
    original_cameras = set()
    for sub in subs:
        run = run_path(root, sub, mode, step, a.drop_roi)
        train_dir = training_path(root, sub, mode)
        meta_dir = dst / "source" / sub
        metadata["training"][sub] = training_snapshot(
            train_dir, meta_dir / "train", step, sub, mode
        )
        uid_file = run / "gen/uids.txt"
        if not uid_file.is_file():
            raise ValueError(
                f"Missing {uid_file}. Check --root, --mode, --steps, --subs and --drop-roi. "
                f"Complete mesh generation for {sub} without --limit before evaluation."
            )
        if preprocess.read_uids(uid_file) != uids:
            raise ValueError(
                f"{uid_file} differs from the full, ordered test list. Check the split and --limit."
            )
        gen = generation_metadata(run, sub, mode, step, uids, a.drop_roi)
        common = ("model", "seed", "texture_size", "simplify", "text")
        if mode in ROI_MODES:
            common += ("decoder",)
        settings.add(tuple(gen.get(k) for k in common))
        ext = run / "a12/external"
        meta = {"run": run, "generation": gen}
        metadata["generated"][sub] = meta
        for src, name in (
            (run / "gen/manifest.json", "gen.json"),
            (run / "pred/manifest.json", "pred.json"),
            (ext / "manifest.json", "a12.json"),
            (ext / "summary.json", "brightness.json"),
        ):
            if src.is_file():
                shutil.copyfile(src, meta_dir / name)
        manifest = read_json(ext / "manifest.json") if (ext / "manifest.json").is_file() else {}
        original = manifest.get("rendering", {})
        if {"res", "elev", "views"} <= original.keys():
            original_cameras.add(
                (int(original["res"]), float(original["elev"]), int(original["views"]))
            )
        if "final" in stages:
            last, entries = final_round(ext, manifest, uids, a.round)
            rounds.add(last)
            meta["a12_round"] = last
            meta["brightness"] = entries
        for tag in stages:
            if tag == "raw":
                meshes, views = run / "gen/meshes", ext / "round_0/render"
                if not all((views / u / f"{i}.png").is_file() for u in uids for i in range(6)):
                    views = run / "gen/render"
            else:
                final = ext / f"round_{last}"
                meshes, views = final / "meshes", final / "render"
            label = f"{sub}_{tag}"
            args = Namespace(
                pred_mesh=meshes,
                gt_mesh=gt_mesh,
                pred_views=views,
                gt_views=gt_views,
                views=6,
                samples=a.samples,
                trials=a.trials,
                seed=a.seed,
                device=device,
                lpips=not a.basic,
                nway=not a.basic,
                fpd_checkpoint=fpd,
                auto_fpd=not a.basic and fpd is None,
                appearance_views=None,
                log_every=a.log_every,
            )
            # GT is identical for every subject, so one CRC pass is sufficient.
            status = check(evaluate, args, objects, a.verify_zip and not jobs)
            checks[label] = status
            show_status(label, status)
            jobs.append((tag, sub, label, args))
    write_report(dst / "protocol.json", metadata)
    write_report(dst / "checks.json", checks)
    if len(settings) > 1 or len(rounds) > 1 or len(original_cameras) > 1:
        raise ValueError(
            "Generation settings or A12 rounds differ across subjects. Evaluate separately."
        )
    for tag, sub, label, args in jobs:
        if checks[label]["pred_mesh"]["missing"]:
            fix = (
                "Complete mesh generation for the full test split."
                if tag == "raw"
                else "Complete A12 or use --stage raw for uncorrected meshes."
            )
            raise ValueError(
                f"Missing {tag} prediction meshes for {sub} in {args.pred_mesh}. {fix} "
                "--render-missing only creates views from existing meshes. See checks.json."
            )
    if a.render_missing and not a.check_files:
        if any(
            s["gt_mesh"]["missing"] or s["gt_views"]["missing"] or s.get("zip_errors")
            for s in checks.values()
        ):
            raise ValueError("Fix missing or damaged inputs before rendering. See checks.json.")
        if any(s["pred_views"]["missing"] for s in checks.values()) and original_cameras:
            if original_cameras != {
                (int(cfg.config.rendering.res), float(cfg.config.rendering.elev), 6)
            }:
                raise ValueError("Use the same 6-view render settings (res, elev) as the A12 run.")
        for tag, sub, label, args in jobs:
            if not checks[label]["pred_views"]["missing"]:
                continue
            args.pred_views = dst / "renders" / label
            print(f"[RENDER] {label} -> {args.pred_views}", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    str(BASE / "prism.py"),
                    "--config",
                    str(cfg.source),
                    "render",
                    "--gpu",
                    str(a.gpu),
                    "--glb",
                    str(args.pred_mesh),
                    "--out",
                    str(args.pred_views),
                    "--views",
                    "6",
                ],
                check=True,
            )
            checks[label] = check(evaluate, args, objects, False)
            show_status(label, checks[label])
            write_report(dst / "checks.json", checks)
    if not all(row["ok"] for row in checks.values()):
        raise ValueError(
            "Incomplete inputs. See checks.json. For missing prediction views, use "
            "--render-missing without --check-files. For GT frames, run prism.py frames --eval-views."
        )
    if a.check_files:
        print("[OK] File checks passed. No metric models were loaded and no scores were computed.")
        return
    rows = []
    for tag, sub, label, args in jobs:
        print(f"[EVAL] {label}", flush=True)
        if a.basic:
            values = evaluate.evaluate_meshes(args, objects)
            values.update(evaluate.evaluate_views(args, objects))
        else:
            # Use the complete UID mapping directly for all eight metrics.
            values = evaluate._evaluate_all(args, objects)
        for key in metrics:
            if key == "PSNR" and values[key] == "Infinity":
                continue
            if not math.isfinite(float(values[key])):
                raise ValueError(f"Non-finite {key} for {label}")
        row = dict(stage=tag, subject=sub, objects=len(objects), **values)
        rows.append(row)
        write_report(dst / (label + ".json"), row)
    summary = aggregate(rows, metrics, stages)
    write_report(dst / "summary.json", summary)
    with (dst / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        out = csv.DictWriter(stream, fieldnames=["stage", "subject", "objects", *metrics])
        out.writeheader()
        out.writerows(summary)
    for row in summary:
        if row["subject"] == "MEAN":
            print("[MEAN]", json.dumps(row))
    print("[DONE]", dst / "summary.csv")


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        KeyError,
        OSError,
        RuntimeError,
        ImportError,
        BadZipFile,
        zlib.error,
        subprocess.CalledProcessError,
    ) as exc:
        sys.exit(f"[ERROR] {exc}")
