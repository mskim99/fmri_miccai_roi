"""ROI-Prism V14-5 and V14-6 feature evaluation, independent of TRELLIS, A12 and rendering.

Run alongside prism.py and the analysis package. Reads existing complete exports. Example:
python evaluate_features_compat.py --config mind3d_pp.yaml --mode v145ab --root /path/to/run --steps 4000 --gpu 0

The reference is the DINO encoding of a single TEST stimulus view. The output
measures decoder agreement with that representation, not 3D reconstruction
or image quality. All accuracies and recalls are fractions. R@1 gives uniform
credit for tied maxima. Same-class retrieval excludes singleton categories.
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import prism
from preprocess import SYN, is_component, read_keys
from train.g33_feat import read_dino
from train.run_io import VARIANTS, fingerprint, run_path, write_report
from analysis.inputs import read_logits, reference_dir, retrieval, verify_export
from analysis.category_baseline import errors


def semantic(folder, uids, labels, mode):
    logits = read_logits(folder / "analysis.npz", uids, mode)
    return None if logits is None else (logits.argmax(axis=1) == labels).astype(float)


def evaluate(folder, gt, uids, labels, mode):
    top = semantic(folder, uids, labels, mode)
    pred_cls, target_cls, losses = [], [], []
    for uid in uids:
        target = gt / f"{uid}.npy"
        source = folder / "tokens" / f"{uid}.npy"
        if source.samefile(target):
            raise ValueError(f"Prediction and reference are the same file for {uid}")
        p, t = read_dino(source), read_dino(target)
        pred_cls.append(p[0].copy())
        target_cls.append(t[0].copy())
        losses.append(errors(p, t))
    cos, hits, within = retrieval(pred_cls, target_cls, labels)
    global_mse, residual_mse = np.asarray(losses).T
    fields = dict(
        cls_cos=cos,
        cls_R1=hits,
        within_class_R1=within,
        global_mse=global_mse,
        residual_mse=residual_mse,
    )
    if top is not None:
        fields["semantic_top1"] = top
    return fields


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_root(args, cfg, subs):
    """Avoid ambiguous selection when experiment directory names vary."""
    if args.search_root is None:
        if args.exclude_root:
            raise ValueError("--exclude-root applies to --search-root only")
        return (args.root or cfg.output_root(args.mode)).expanduser().resolve()
    base = args.search_root.expanduser().resolve()
    excluded = {p.expanduser().resolve() for p in args.exclude_root}
    if not base.is_dir():
        raise FileNotFoundError(base)
    # Inspect only the output root and its first two experiment levels.
    pattern = f"{args.mode}/decoder_{args.steps[0]}.pt"
    candidates = {
        path.parent.parent.resolve()
        for prefix in ("", "*/", "*/*/")
        for path in base.glob(prefix + pattern)
        if path.is_file()
    }
    approved = []
    for root in sorted(candidates):
        if not root.is_relative_to(base) or any(root.is_relative_to(p) for p in excluded):
            continue
        if not all((root / args.mode / f"decoder_{s}.pt").is_file() for s in args.steps):
            continue
        dirs = [
            run_path(root, sub, args.mode, s, args.drop_roi) / "pred"
            for s in args.steps
            for sub in subs
        ]
        if all(
            (d / name).is_file()
            for d in dirs
            for name in ("ready.json", "manifest.json", "analysis.npz")
        ) and all((d / "tokens").is_dir() for d in dirs):
            approved.append(root)
        else:
            print(f"[SKIP] Incomplete prediction set at {root}")
    if len(approved) != 1:
        paths = ", ".join(map(str, approved)) or "none"
        raise ValueError(
            f"Found {len(approved)} eligible {args.mode} roots under {base}: {paths}. "
            "Select the mesh experiment explicitly with --root instead of --search-root and --exclude-root."
        )
    return approved[0]


def options():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, default=prism.DEFAULT)
    roots = p.add_mutually_exclusive_group()
    roots.add_argument(
        "--root", type=Path, help="Training output root, above the mode and subject directories"
    )
    roots.add_argument(
        "--search-root",
        type=Path,
        help="Select only a unique experiment up to two levels below this directory",
    )
    p.add_argument(
        "--exclude-root",
        type=Path,
        action="append",
        default=[],
        help="Skip this experiment during search. Repeatable.",
    )
    p.add_argument("--mode", default=None, choices=VARIANTS)
    p.add_argument(
        "--steps", type=int, nargs="+", default=[4000], help="Completed prediction steps"
    )
    p.add_argument("--subs", help="Comma-separated subjects, default from YAML")
    p.add_argument("--drop-roi", help="Only for existing ROI ablation predictions")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--gt-dino", type=Path, help="Read-only TEST targets, one <uid>.npy each")
    source.add_argument(
        "--frames", type=Path, help="GT stimulus directory, defaults to paths.gt_views"
    )
    p.add_argument("--cache-dir", type=Path, help="Parent for automatic test-only DINO cache")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", help="Override DINO extraction device, e.g. cpu or cuda:1")
    return p.parse_args()


def main():
    args = options()
    cfg = prism.Settings(args.config)
    args.mode = args.mode or cfg.config.method_cd.variant
    subs = args.subs or prism.csv_option(cfg.config.method_cd.subjects)
    subs = [s.strip() for s in subs.split(",")]
    if len(set(subs)) != len(subs) or not all(map(is_component, subs)):
        raise ValueError("Use unique subject names")
    if min(args.steps) < 1 or len(set(args.steps)) != len(args.steps):
        raise ValueError("Use distinct positive steps")
    if args.drop_roi and not is_component(args.drop_roi):
        raise ValueError("Invalid ROI name")
    keys = read_keys(cfg.data, "test")
    uids = [k.split("/")[1] for k in keys]
    labels = np.array([SYN.index(k.split("/")[0]) for k in keys])
    train = {k.split("/")[1] for k in read_keys(cfg.data, "train")}
    if train.intersection(uids):
        raise ValueError("Train and test UIDs overlap")
    if len(keys) < 2:
        raise ValueError("At least two test objects are needed for retrieval")
    root = select_root(args, cfg, subs)
    print(f"[RUN] mode={args.mode} steps={args.steps} root={root}", flush=True)
    exports = {}
    formats = set()
    for step in args.steps:
        weights = root / args.mode / f"decoder_{step}.pt"
        for subject in subs:
            folder = run_path(root, subject, args.mode, step, args.drop_roi) / "pred"
            if not (folder / "ready.json").is_file():
                raise FileNotFoundError(
                    f"Incomplete predictions at {folder}. Run v4-predict first."
                )
            fmt = verify_export(folder, weights, uids, args.mode, step, subject, args.drop_roi)
            formats.add(fmt)
            exports[step, subject] = folder

    if len(formats) != 1:
        raise ValueError("Mixed decoder formats in the selected experiment")
    print(f"[CHECK] Verified {len(exports)} prediction sets | {next(iter(formats))}")
    gt = reference_dir(args, cfg, keys, exports.values())
    gt_hash = fingerprint([gt / f"{u}.npy" for u in uids])
    n = len(uids)
    counts = np.bincount(labels)[labels]
    eligible = counts > 1
    chance = float(np.mean(1.0 / counts[eligible])) if eligible.any() else None
    print(f"[TEST] {n} objects | R@1 chance={1 / n:.4f} | within-class chance={chance}")
    summary, per_uid = [], []
    for step in args.steps:
        group = []
        for sub in subs:
            scores = evaluate(exports[step, sub], gt, uids, labels, args.mode)
            avg = {
                k: float(np.nanmean(v)) if np.isfinite(v).any() else None for k, v in scores.items()
            }
            group.append(avg)
            for i, uid in enumerate(uids):
                values = {k: float(v[i]) if np.isfinite(v[i]) else None for k, v in scores.items()}
                per_uid.append(
                    dict(
                        step=step,
                        subject=sub,
                        uid=uid,
                        synset=SYN[labels[i]],
                        same_class_candidates=int(counts[i]),
                        **values,
                    )
                )
        group.append(
            {
                k: float(np.mean([row[k] for row in group])) if v is not None else None
                for k, v in group[0].items()
            }
        )
        for sub, row in zip(subs + ["MEAN"], group):
            summary.append(
                dict(
                    mode=args.mode,
                    step=step,
                    subject=sub,
                    objects=n,
                    within_class_objects=int(eligible.sum()),
                    **row,
                )
            )
            print(
                f"[{step} {sub}] "
                + " | ".join(f"{k} {v:.5f}" for k, v in row.items() if v is not None)
            )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = root / "evaluation_features" / f"{args.mode}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    save_csv(out / "summary.csv", summary)
    save_csv(out / "per_uid.csv", per_uid)
    write_report(
        out / "protocol.json",
        dict(
            scope="test stimulus feature proxies, no mesh or rendered metrics",
            mode=args.mode,
            export_format=next(iter(formats)),
            config=str(args.config.resolve()),
            steps=args.steps,
            drop_roi=args.drop_roi,
            subjects=subs,
            uids=uids,
            reference_folder=str(gt),
            reference_hash=gt_hash,
            reference_source="external" if args.gt_dino else "stimulus",
            configured_view=int(cfg.config.preprocessing.view),
            configured_thr=int(cfg.config.preprocessing.thr),
            chance_R1=1 / n,
            chance_within_class_R1=chance,
            predictions={
                str(folder): fingerprint([folder / "ready.json"]) for folder in exports.values()
            },
        ),
    )
    print(f"[DONE] {out / 'summary.csv'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        sys.exit(f"[ERROR] {exc}")
