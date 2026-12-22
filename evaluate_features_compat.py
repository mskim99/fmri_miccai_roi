"""ROI-Prism V13.3 and V14 feature evaluation, independent of TRELLIS, A12 and rendering.

Place next to V14-4B prism.py. Reads existing complete exports. Example:
python evaluate_features_compat.py --config mind3d_pp.yaml --mode v144b --root /path/to/run --steps 4000 --gpu 0

The reference is the DINO encoding of a single TEST stimulus view. The output
measures decoder agreement with that representation, not 3D reconstruction
or image quality. All accuracies and recalls are fractions. R@1 gives uniform
credit for tied maxima. Same-class retrieval excludes singleton categories.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import prism
from preprocess import SYN, is_component, read_keys
from train.g33_feat import read_dino
from train.run_io import VARIANTS, fingerprint, read_json, record_run, run_path, write_report
from train.v4_predict import verify_predictions

NET = "dinov2_vitl14_reg"
GLOBAL = 5  # CLS plus four registers, followed by 37 x 37 patches


def reference_dir(args, cfg, keys, predictions):
    """Create only evaluation references. User-provided targets are strictly read-only."""
    uids = [k.split("/")[1] for k in keys]
    c = cfg.config
    view, thr = int(c.preprocessing.view), int(c.preprocessing.thr)
    if not 0 <= view < 6 or not 1 <= thr <= 255:
        raise ValueError("Check preprocessing.view and preprocessing.thr")
    if args.gt_dino is not None:
        folder = args.gt_dino.expanduser().resolve()
        if any(folder == (pred / "tokens").resolve() for pred in predictions):
            raise ValueError("A prediction directory cannot be the reference.")
        missing = [u for u in uids if not (folder / f"{u}.npy").is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} TEST references missing in {folder}, first {missing[0]}. "
                "Omit --gt-dino to build the test cache from stimulus frames."
            )
        meta = folder / "manifest.json"
        if meta.is_file():
            info = read_json(meta)
            if info.get("format") == "roi-prism-test-dino-v1" and (
                info.get("keys") != keys
                or info.get("view") != view
                or info.get("threshold") != thr
                or info.get("encoder") != NET
            ):
                raise ValueError(
                    "Test reference metadata differs from annotations or preprocessing"
                )
        print("[GT] Using supplied test features. Verify their view, encoder and preprocessing.")
        return folder

    frames = (
        Path(args.frames or c.paths.gt_views or Path(c.paths.targets) / "frames")
        .expanduser()
        .resolve()
    )
    files = [frames / u / f"{view}.png" for u in uids]
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} stimulus images, first {missing[0]}. "
            "Set --frames to the stimulus frame root or supply --gt-dino."
        )
    recipe = dict(
        format="roi-prism-test-dino-v1",
        encoder=NET,
        keys=keys,
        view=view,
        threshold=thr,
        images=fingerprint(files),
    )
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]
    base = args.cache_dir or Path(c.paths.targets) / "dino_eval_test"
    folder = base.expanduser().resolve() / digest
    record_run(folder, recipe)
    missing = [u for u in uids if not (folder / f"{u}.npy").is_file()]
    print(f"[GT] view={view} cached={len(uids) - len(missing)}/{len(uids)} | {folder}", flush=True)
    if missing:
        from inference import run_dinov2

        device = args.device or f"cuda:{args.gpu}"
        with TemporaryDirectory() as tmp:
            names = Path(tmp) / "test_uids.txt"
            names.write_text("\n".join(missing) + "\n", encoding="utf-8")
            run_dinov2(
                argparse.Namespace(
                    frames=frames,
                    uid_list=names,
                    limit=0,
                    view=view,
                    thr=thr,
                    device=device,
                    out=folder,
                )
            )
    return folder


def errors(pred, gt):
    """Two unweighted MSEs matching train.v4_decoder.branch_losses."""
    diff = np.subtract(pred, gt, dtype=np.float32)
    local = diff[GLOBAL:]
    mean = local.mean(axis=0, keepdims=True)
    glob = np.concatenate((diff[:GLOBAL], mean), axis=0)
    local -= mean
    np.square(local, out=local)
    return float(np.mean(glob * glob)), float(local.mean())


def retrieval(pred_cls, gt_cls, classes):
    """Paired cosine and predicted-to-reference identification, with ties."""

    def normalize(x):
        x = np.asarray(x, dtype=np.float64)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        if (norm == 0).any() or not np.isfinite(norm).all():
            raise ValueError("Invalid or zero CLS vector")
        return x / norm

    similarity = normalize(pred_cls) @ normalize(gt_cls).T
    same = classes[:, None] == classes[None, :]

    def hits(scores):
        tied = scores == scores.max(axis=1, keepdims=True)
        return np.diag(tied).astype(float) / tied.sum(axis=1)

    within = hits(np.where(same, similarity, -np.inf))
    within[same.sum(axis=1) < 2] = np.nan
    return np.diag(similarity).clip(-1, 1), hits(similarity), within


def semantic(folder, uids, labels, mode):
    with np.load(folder / "analysis.npz", allow_pickle=False) as a:
        if list(a["uids"]) != uids:
            raise ValueError(f"Prediction UID order mismatch in {folder}")
        if mode == "c2":
            return None
        if list(a["classes"]) != SYN:
            raise ValueError(f"Class order mismatch in {folder}")
        logits = a["logits"]
    if logits.shape != (len(uids), len(SYN)) or not np.isfinite(logits).all():
        raise ValueError(f"Invalid classification scores in {folder}")
    return (logits.argmax(axis=1) == labels).astype(float)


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


def verify_export(folder, weights, uids, mode, step, sub, drop_roi):
    """Validate the native V14 receipt or the original V13.3 C/C-2/CD receipt."""
    meta = read_json(folder / "manifest.json")
    expected = dict(subject=sub, v4_mode=mode, step=step, run=folder.parent.name, uids=uids)
    if (
        any(meta.get(key) != value for key, value in expected.items())
        or meta.get("drop_roi") != drop_roi
    ):
        raise ValueError(f"Subject, mode, step, ROI or UID mismatch at {folder}")
    if "decoder_format" in meta:
        verify_predictions(folder, weights, uids)
        return meta["decoder_format"]
    if mode not in ("c", "c2", "cd"):
        raise ValueError(f"Expected a V14 export at {folder}")
    # V13.3 has no decoder_format in pred/manifest.json. Verify its original hashes,
    # without loading a legacy decoder or writing anything into the experiment.
    manifest = weights.parent / "manifest.json"
    if manifest.is_file():
        training = read_json(manifest)
        if training.get("format") != "roi-prism-cd-v1" or training.get("variant") != mode:
            raise ValueError(f"Unexpected legacy training manifest at {manifest}")
    ready = read_json(folder / "ready.json")
    hashes = ready.get("tokens", {})
    if (
        meta.get("decoder") != fingerprint([weights])
        or ready.get("manifest") != fingerprint([folder / "manifest.json"])
        or ready.get("analysis") != fingerprint([folder / "analysis.npz"])
        or not isinstance(hashes, dict)
        or list(hashes) != uids
        or {p.stem for p in (folder / "tokens").glob("*.npy")} != set(uids)
        or any(hashes[u] != fingerprint([folder / "tokens" / f"{u}.npy"]) for u in uids)
    ):
        raise ValueError(f"Inconsistent legacy receipt, checkpoint or tokens at {folder}")
    return "roi-prism-cd-v1"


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
    p.add_argument("--mode", default="v144b", choices=VARIANTS)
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
