#!/usr/bin/env python3
"""Read-only ROI-Prism diagnostics. Run next to prism.py.

--task category  Compare saved predictions to DINO category templates.
--task internal  Trace the decoder using original G33 queries and a saved checkpoint.
                 V14-8 also scores the spatial head using the training DINO cache.
                 V14-10 and V14-11 also record native-grid patch update energies.
--task all       Run both, with optional --ablate, --probe and --save-features.
No training, mesh generation, rendering, or changes to the source experiment.
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import prism
from analysis.category_baseline import build_means, evaluate_category, summarize_category
from analysis.inputs import read_export, read_split, reference_dir
from analysis.paired import layer_means, replay, summarize_replays
from analysis.probe import probe
from analysis.uncertainty import paired_intervals
from analysis.representation import describe_layers, dino_reference
from preprocess import SYN, is_component
from train.g33_feat import read_dino
from train.roi_masks import ROI_NAMES
from train.run_io import (
    GROUP_VARIANTS,
    V148_VARIANTS,
    PATCH_VARIANTS,
    V1411_VARIANTS,
    VARIANTS,
    fingerprint,
    write_report,
)


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--config", type=Path, default=prism.DEFAULT)
    p.add_argument("--mode", choices=VARIANTS, default=None)
    p.add_argument(
        "--task",
        choices=["category", "internal", "all"],
        help="Defaults to all",
    )
    p.add_argument(
        "--root", type=Path, help="Training output directory containing <mode>/ and sub-*/"
    )
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--subs", help="Comma-separated subjects, default from YAML")
    p.add_argument("--dino", type=Path, help="Training DINO directory. Defaults to g33.dino")
    p.add_argument(
        "--gt-dino", type=Path, help="Read-only test DINO directory containing <uid>.npy"
    )
    p.add_argument("--frames", type=Path, help="Stimulus frames for building/reusing test targets")
    p.add_argument("--cache-dir", type=Path, help="Parent of automatically keyed test cache")
    p.add_argument("--report-dir", type=Path, help="Parent directory for a unique report")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", help="Override --gpu, e.g. cpu or cuda:1")
    p.add_argument("--batch-size", type=int, default=8, help="Decoder replay batch size")
    p.add_argument("--patch-grid", type=int, default=4, help="Internal RSA pooling grid (2 to 37)")
    p.add_argument("--seed", type=int, default=42, help="Within-category donor seed")
    p.add_argument(
        "--ablate",
        action="store_true",
        help="Include ROI swaps and applicable patch, semantic and profile ablations",
    )
    p.add_argument(
        "--probe",
        action="store_true",
        help="Extra inference on training UIDs for nearest-centroid probes",
    )
    p.add_argument(
        "--save-features", action="store_true", help="Store per-subject activations in NPZ"
    )
    p.add_argument(
        "--all-detail-donors",
        action="store_true",
        help="Run all other UIDs per class for swap_detail. Implies --ablate.",
    )
    a = p.parse_args(argv)
    if a.all_detail_donors:
        a.ablate = True
    a.task = a.task or "all"
    if a.task == "category" and (a.ablate or a.probe or a.save_features):
        p.error("--ablate, --probe and --save-features require --task internal or all")
    if a.steps < 1 or a.gpu < 0 or a.batch_size < 1 or a.seed < 0 or not 2 <= a.patch_grid <= 37:
        p.error("Check steps, gpu, batch size, seed and patch grid")
    if a.gt_dino and (a.frames or a.cache_dir):
        p.error("--gt-dino already supplies test targets. Omit --frames and --cache-dir.")
    a.device = a.device or f"cuda:{a.gpu}"
    if a.device == "cuda":
        a.device = f"cuda:{a.gpu}"
    return a


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def category_report(report, exports, gt, means, keys):
    results = []
    by_class = []
    summary = []
    for sub, (folder, logits, _) in exports.items():
        print(f"[CATEGORY] {sub} | model, global, predicted, oracle", flush=True)
        rows = evaluate_category(means, keys, folder / "tokens", gt, logits)
        results.extend(dict(subject=sub, **row) for row in rows)
        summary.append(dict(subject=sub, **summarize_category(rows)))
        for synset in sorted({r["synset"] for r in rows}):
            group = [r for r in rows if r["synset"] == synset]
            by_class.append(
                dict(
                    subject=sub,
                    synset=synset,
                    n_fit=means.counts[synset],
                    **summarize_category(group),
                )
            )
    summary.append(dict(subject="MEAN", **summarize_category(results)))
    comparison = []
    for row in summary:
        for method in ("global", "predicted", "oracle", "model"):
            if row[f"{method}_glob_mse"] is None:
                continue
            comparison.append(
                dict(
                    subject=row["subject"],
                    method=method,
                    glob_mse=row[f"{method}_glob_mse"],
                    res_mse=row[f"{method}_res_mse"],
                    gain_glob=row.get(f"gain_vs_{method}_glob"),
                    gain_res=row.get(f"gain_vs_{method}_res"),
                )
            )
    print("[MEAN] method       glob_mse    res_mse", flush=True)
    for item in comparison:
        if item["subject"] == "MEAN":
            print(
                f"       {item['method']:<12} {item['glob_mse']:.6f}    {item['res_mse']:.6f}",
                flush=True,
            )
    save_csv(report / "category_table.csv", comparison)
    save_csv(report / "category_summary.csv", summary)
    save_csv(report / "category_by_class.csv", by_class)
    save_csv(report / "category_per_uid.csv", results)
    conditional = []
    for correct in (1, 0):
        group = [r for r in results if r["semantic_top1"] == correct]
        if group:
            conditional.append(dict(correct=correct, **summarize_category(group)))
    save_csv(report / "category_by_semantic.csv", conditional)
    save_csv(report / "category_intervals.csv", paired_intervals(results))
    for key in (
        "gain_vs_predicted_res",
        "gain_vs_oracle_res",
        "within_res_R1",
        "within_res_chance",
    ):
        x = summary[-1][key]
        print(f"[MEAN] {key} = " + ("NA" if x is None else f"{x:.3%}"), flush=True)
    overall = summary[-1]
    print(
        f"[MEAN] instance_cos={overall['instance_cos']} | identified UIDs "
        f"{overall['identified_uids']}/{overall['retrievable_uids']}",
        flush=True,
    )


def write_spatial_report(report, rows):
    from analysis.spatial_alignment import summarize_spatial

    summaries = summarize_spatial(rows)
    save_csv(report / "spatial_alignment.csv", summaries)
    save_csv(report / "spatial_alignment_per_uid.csv", rows)
    for key in ("spatial_mse", "zero_mse", "gain_vs_zero", "spatial_cos", "within_spatial_R1"):
        value = summaries[-1][key]
        print(f"[SPATIAL] {key} = " + ("NA" if value is None else f"{value:.6f}"), flush=True)


def internal_report(a, report, root, refs, keys, uids, gt, exports, meta, means, info):
    from analysis.extract_roi import Extractor

    ex = Extractor(
        root,
        a.steps,
        device=a.device,
        batch_size=a.batch_size,
        patch_grid=a.patch_grid,
        mode=a.mode,
    )
    if (
        ex.refs != refs
        or ex.classes != SYN
        or ex.digest != meta["bank"]
        or ex.subjects != meta["subjects"]
    ):
        raise ValueError("Checkpoint metadata and training manifest differ")
    labels = [k.split("/")[0] for k in keys]
    reference = dino_reference((read_dino(gt / f"{u}.npy") for u in uids), patch_grid=a.patch_grid)
    spatial_gt = None
    if a.mode in V148_VARIANTS:
        from analysis.spatial_alignment import score_spatial, spatial_reference

        spatial_gt = spatial_reference(means, keys, gt)
    spatial_rows = []
    layers, rows, checks = [], [], []
    for sub, saved in exports.items():
        features, paired, check = replay(
            ex,
            sub,
            keys,
            saved,
            gt,
            ablate=a.ablate,
            seed=a.seed,
            all_detail_donors=a.all_detail_donors,
        )
        if spatial_gt is not None:
            spatial_rows.extend(score_spatial(sub, keys, features["spatial_residual"], spatial_gt))
        checks.append(check)
        rows.extend(paired)
        layer_rows = describe_layers(features, labels, reference, ROI_NAMES, subject=sub)
        if a.probe:
            probe(ex, sub, refs, keys, features, layer_rows)
        layers.extend(layer_rows)
        # Publish one subject at a time. If the next replay is interrupted, the
        # last successful CSVs remain usable and protocol.json stays incomplete.
        with TemporaryDirectory(dir=report) as tmp:
            stage = Path(tmp)
            if a.save_features:
                np.savez(
                    stage / f"{sub}_features.npz",
                    uids=uids,
                    synsets=labels,
                    classes=SYN,
                    refs=refs,
                    roi_names=ROI_NAMES,
                    **features,
                )
            save_csv(stage / "representation.csv", layers + layer_means(layers))
            save_csv(stage / "replay_check.csv", checks)
            save_csv(stage / "intervention_summary.csv", summarize_replays(rows))
            save_csv(stage / "intervention_per_uid.csv", rows)
            for path in list(stage.iterdir()):
                path.replace(report / path.name)
        del features
        info["subjects_completed"].append(sub)
        write_report(report / "protocol.json", info)
        print(f"[DIAG] saved {sub} | {len(checks)}/{len(exports)}", flush=True)
    if spatial_rows:
        write_spatial_report(report, spatial_rows)


def main(argv=None):
    a = options(argv)
    cfg = prism.Settings(a.config)
    a.mode = a.mode or cfg.config.method_cd.variant
    if a.all_detail_donors and a.mode not in GROUP_VARIANTS:
        raise ValueError("--all-detail-donors needs v146ab, v146abc or v146random")
    root = (a.root or cfg.output_root(a.mode)).expanduser().resolve()
    subjects = [
        s.strip() for s in (a.subs or prism.csv_option(cfg.config.method_cd.subjects)).split(",")
    ]
    if (
        "MEAN" in subjects
        or not all(map(is_component, subjects))
        or len(set(subjects)) != len(subjects)
    ):
        raise ValueError("Use distinct valid subject names")
    dino = None
    if a.task != "internal" or a.mode in V148_VARIANTS:
        dino = a.dino or prism.optional_path(cfg.config.g33.dino)
        if dino is None:
            raise ValueError("Specify --dino for the training DINO directory")
        dino = dino.expanduser().resolve()
    print(f"[DIAG] {a.task} | {a.mode} step={a.steps} | {root}", flush=True)
    refs, val, keys, uids, meta, bank = read_split(cfg, root, a.mode, subjects, dino)
    exports = {s: read_export(root, a.mode, a.steps, s, uids, meta, bank) for s in subjects}
    gt = reference_dir(a, cfg, keys, [v[0] for v in exports.values()])
    for folder, _, _ in exports.values():
        for u in uids:
            if (folder / "tokens" / f"{u}.npy").samefile(gt / f"{u}.npy"):
                raise ValueError(f"Prediction and target alias for {u}")
    parent = (a.report_dir or root / "diagnostics").expanduser().resolve()
    name = f"{a.mode}_step_{a.steps}_{a.task}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    report = parent / name
    report.mkdir(parents=True, exist_ok=False)
    print(f"[REPORT] {report}", flush=True)
    info = dict(
        status="incomplete",
        subjects_completed=[],
        version=1,
        options=vars(a),
        root=root,
        subjects=subjects,
        config=cfg.source,
        train_dino=dino,
        gt_dino=gt,
        fit_keys=refs,
        val_uids=val,
        test_keys=keys,
        classes=SYN,
        roi_names=ROI_NAMES,
        training_dino_hash=meta["dino"],
        bank_hash=meta["bank"],
        test_dino_hash=fingerprint([gt / f"{u}.npy" for u in uids]),
        export_manifests={s: v[2] for s, v in exports.items()},
    )
    if a.mode in PATCH_VARIANTS:
        info["patch_source"] = "pre_pool_vit_per_roi"
        info["patch_centered"] = a.mode in V1411_VARIANTS
        info["residual_decoder"] = a.mode == "v1411ab"
        info["profile_fusion"] = "late_patch" if a.mode == "v1410ab" else "early_roi"
    write_report(report / "protocol.json", info)
    means = None
    if dino is not None:
        means = build_means(refs, dino, set(uids) | set(val))
        info["template_counts"] = means.counts
    if a.task != "internal":
        category_report(report, exports, gt, means, keys)
    if a.task != "category":
        internal_report(a, report, root, refs, keys, uids, gt, exports, meta, means, info)
    else:
        info["subjects_completed"] = list(exports)
    info["status"] = "complete"
    write_report(report / "protocol.json", info)
    print(f"[OK] {report}", flush=True)
    return report


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        raise SystemExit(1)
