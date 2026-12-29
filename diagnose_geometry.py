"""Within-category retrieval on existing raw meshes. Place beside evaluate.py.

No model training, prediction, mesh generation, rendering or network calls.
The first --run is the reference in paired.csv. File order never defines identity.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import os
import re
import sys
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile

import numpy as np


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--protocol",
        type=Path,
        required=True,
        help="A complete diagnostic ZIP, extracted report folder or protocol.json",
    )
    p.add_argument("--gt-mesh", type=Path, help="ShapeNetCore directory")
    p.add_argument(
        "--run",
        action="append",
        metavar="LABEL=PATH",
        help="Absolute run root or explicit mesh directory containing {subject}. Repeat per method.",
    )
    p.add_argument(
        "--subs", help="Comma-separated subset. Default all subjects in the protocol."
    )
    p.add_argument(
        "--common-subs",
        action="store_true",
        help="Keep only subjects with every prediction UID present in every run. Report exclusions.",
    )
    p.add_argument(
        "--scan-root",
        type=Path,
        action="append",
        help="Inventory existing mesh directories under an output root. Repeatable. No scoring.",
    )
    p.add_argument("--out", type=Path, help="Parent for new timestamped reports")
    p.add_argument(
        "--check",
        action="store_true",
        help="Only check local imports and file coverage",
    )
    p.add_argument("--samples", type=int, default=2048, help="Surface samples per mesh")
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Evaluation seed, independent of generation",
    )
    p.add_argument(
        "--draws", type=int, default=20000, help="Stratified paired UID bootstrap draws"
    )
    p.add_argument(
        "--emd",
        action="store_true",
        help="Also solve exact uniform EMD for every candidate (slow)",
    )
    p.add_argument(
        "--normalization",
        choices=("axis", "isotropic", "both"),
        default="axis",
        help="Legacy per-axis min/max or box-centred longest-side scaling",
    )
    p.add_argument(
        "--link-run",
        help="Label of the model from --protocol, e.g. V15Base, for optional feature vs geometry comparisons",
    )
    a = p.parse_args(argv)
    if a.scan_root:
        if a.run or a.common_subs or a.link_run or a.out or a.gt_mesh or a.check:
            p.error("Use --scan-root with --protocol and optionally --subs only")
    elif not a.run or a.gt_mesh is None:
        p.error("Scoring and --check require --run and --gt-mesh")
    elif not a.check and a.out is None:
        p.error("--out is required to save results")
    if a.samples < 2 or a.seed < 0 or a.draws < 1:
        p.error("Use --samples >= 2, --seed >= 0 and --draws >= 1")
    return a


def cohort(path, subs):
    path = path / "protocol.json" if path.is_dir() else path
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as z:
            members = [
                e
                for e in z.infolist()
                if Path(e.filename).name == "protocol.json"
                and "__MACOSX" not in Path(e.filename).parts
            ]
            if len(members) != 1:
                raise ValueError(
                    "Expected exactly one protocol.json in the diagnostic ZIP"
                )
            raw = z.read(members[0])
    else:
        raw = path.read_bytes()
    p = json.loads(raw)
    if p.get("status") != "complete":
        raise ValueError("Expected a completed diagnostic report")
    available = p["subjects"]
    names = available if subs is None else [s.strip() for s in subs.split(",")]
    safe = re.compile(r"[A-Za-z0-9_-]+")
    if (
        not names
        or not set(names) <= set(available)
        or len(set(names)) != len(names)
        or any(not safe.fullmatch(s) for s in names)
    ):
        raise ValueError(f"Choose distinct --subs from {available}")
    objects, groups, seen = [], defaultdict(list), set()
    for key in p["test_keys"]:
        syn, sep, uid = key.partition("/")
        if not sep or not safe.fullmatch(syn) or not safe.fullmatch(uid) or uid in seen:
            raise ValueError(f"Invalid or duplicate test UID: {key!r}")
        groups[syn].append(len(objects))
        objects.append((syn, uid))
        seen.add(uid)
    excluded = [s.split("/")[-1] for s in p.get("fit_keys", []) + p.get("val_uids", [])]
    if seen.intersection(excluded):
        raise ValueError("Overlapping test and training or validation UIDs")
    if not groups or any(len(ids) < 2 for ids in groups.values()):
        raise ValueError("Every test category must contain at least two distinct UIDs")
    return names, objects, groups, hashlib.sha256(raw).hexdigest()


class MissingSubject(FileNotFoundError):
    """A missing prediction directory. Ambiguity is always a hard error."""


def mesh_root(pattern, sub, single):
    """No implicit A12, seed or checkpoint choice. Resolve only known raw layouts."""
    explicit = "{subject}" in pattern
    root = Path(pattern.replace("{subject}", sub))
    if not root.is_absolute():
        raise ValueError(f"Use an absolute run path for {sub}: {root}")
    if not root.is_dir() and explicit:
        raise MissingSubject(f"{sub}: no mesh directory at {root}")
    if not root.is_dir():
        raise FileNotFoundError(f"Missing absolute run directory for {sub}: {root}")
    if explicit:
        return root.resolve()
    if single and root.name == "meshes":
        return root.resolve()
    candidates = set()
    for parent in [root, root / "inference"]:
        for name in [sub, f"{sub}_keep"]:
            folder = parent / name
            if not folder.is_dir():
                continue
            for path in [
                folder / "meshes",
                folder / "gen/meshes",
                *folder.glob("*/gen/meshes"),
            ]:
                if path.is_dir():
                    candidates.add(path.resolve())
    if not candidates:
        raise MissingSubject(
            f"{sub} under {root}: no matching raw meshes. Check {sub}_keep/meshes, "
            f"{sub}/meshes or {sub}/<step>/gen/meshes."
        )
    if len(candidates) != 1:
        msg = ", ".join(map(str, sorted(candidates)))
        raise ValueError(
            f"{sub} under {root}: {msg}. Supply the exact path including "
            "{subject}, for example .../{subject}/v15base_step_20000/gen/meshes"
        )
    return candidates.pop()


def parse_runs(runs):
    patterns = {}
    for item in runs:
        label, sep, pattern = item.partition("=")
        if (
            not sep
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_+.-]*", label)
            or label in patterns
            or not Path(pattern).is_absolute()
        ):
            raise ValueError("Use --run uniqueLabel=/absolute/path for each method")
        patterns[label] = pattern
    return patterns


def resolve(runs, subjects):
    roots, used = {}, set()
    for label, pattern in parse_runs(runs).items():
        roots[label] = {}
        for sub in subjects:
            root = mesh_root(pattern, sub, len(subjects) == 1)
            if root in used:
                raise ValueError(
                    f"Cannot reuse the same directory for two runs or subjects: {root}"
                )
            roots[label][sub] = root
            used.add(root)
        if len(subjects) > 1 and "{subject}" not in pattern:
            # A single step per subject still does not guarantee a shared step.
            layouts = {
                str(folder).replace(sub, "{subject}")
                for sub, folder in roots[label].items()
            }
            if len(layouts) != 1:
                raise ValueError(
                    f"{label} resolved to inconsistent run or checkpoint paths: "
                    + ", ".join(sorted(layouts))
                    + ". Use an explicit path with {subject}."
                )
    return roots


def coverage(evaluator, folder, objects):
    if not hasattr(evaluator, "_mesh_file"):
        raise ImportError(
            f"Need the project's evaluate._mesh_file from evaluate.py. Found {evaluator.__file__}"
        )
    missing = [
        f"{c}/{u}" for c, u in objects if evaluator._mesh_file(folder, c, u) is None
    ]
    return len(objects) - len(missing), missing


def inventory(evaluator, roots, subjects, objects):
    """Read-only candidate search. Do not infer model identity from filenames."""
    seen = set()
    skip = {
        "render",
        "renders",
        "tokens",
        "frames",
        "pred",
        "roi_bank",
        "v15_vit_cache",
        "textures",
        "evaluation_v4",
    }

    def warning(exc):
        print(f"[SCAN WARNING] {exc}", file=sys.stderr)

    for root in roots:
        if not root.is_absolute() or not root.is_dir():
            print(f"[SCAN WARNING] Missing absolute directory: {root}", file=sys.stderr)
            continue
        print(f"[SCAN] {root} | max depth 8 | symlink directories are not traversed")
        for here, dirs, _ in os.walk(root, onerror=warning, followlinks=False):
            folder = Path(here)
            depth = len(folder.relative_to(root).parts)
            dirs[:] = sorted(
                d for d in dirs if d not in skip and not d.startswith(".") and depth < 8
            )
            if folder.name not in ("meshes", "mesh"):
                continue
            dirs.clear()
            matches = [
                s
                for s in subjects
                if any(part == s or part.startswith(s + "_") for part in folder.parts)
            ]
            if not matches or folder in seen:
                continue
            seen.add(folder)
            n, _ = coverage(evaluator, folder, objects)
            print(
                f"[CANDIDATE] {','.join(matches)} | pred_mesh={n}/{len(objects)} | {folder}",
                flush=True,
            )
    print(
        f"[SCAN] {len(seen)} candidates. Confirm model and step before use. No scoring."
    )


def select_subjects(a, evaluator, requested, objects):
    patterns = parse_runs(a.run)
    records = []
    eligible = []
    for sub in requested:
        complete = True
        for label, pattern in patterns.items():
            root = None
            try:
                root = mesh_root(pattern, sub, len(requested) == 1)
                if a.common_subs or hasattr(evaluator, "_mesh_file"):
                    count, missing = coverage(evaluator, root, objects)
                    reason = f"first missing {missing[0]}" if missing else ""
                else:
                    # Older evaluate.py modules can still perform the original strict check.
                    count, reason = None, ""
            except MissingSubject as e:
                count, reason = 0, str(e)
            if reason:
                complete = False
            records.append(
                dict(
                    subject=sub,
                    run=label,
                    pred_mesh=count,
                    total=len(objects),
                    folder=str(root or ""),
                    reason=reason,
                )
            )
            print(
                f"[COVERAGE] {label}/{sub} | pred_mesh={count}/{len(objects)} | {root or ''} {reason}",
                flush=True,
            )
        if complete:
            eligible.append(sub)
    excluded = [s for s in requested if s not in eligible]
    for row in records:
        row["included"] = row["subject"] in eligible
    if excluded:
        print(f"[INCOMPLETE] {','.join(excluded)}")
        if not eligible:
            raise ValueError(
                "No subjects with a complete set of predictions across all requested runs. Check --scan-root and --run."
            )
        if not a.common_subs:
            first = next(r for r in records if r["reason"])
            raise FileNotFoundError(
                f"{first['run']}/{first['subject']}: {first['reason']} "
                f"Complete across all runs: --subs {','.join(eligible)}. "
                "Use --common-subs to explicitly restrict both sides or --scan-root to locate other runs."
            )
        print(f"[EXCLUDED FROM ALL RUNS] {','.join(excluded)}")
    print(
        f"[PAIRED SUBJECTS] {','.join(eligible)} | {len(eligible)}/{len(requested)} requested"
    )
    return eligible, records


def inputs(evaluator, roots, gt, objects, stack):
    if not gt.is_dir():
        raise FileNotFoundError(f"ShapeNet directory not found: {gt}")
    entries, missing_all = {}, []
    for label, paths in roots.items():
        for sub, root in paths.items():
            args = SimpleNamespace(pred_mesh=root, gt_mesh=gt, log_every=0)
            pairs, missing = evaluator.mesh_inputs(args, objects, stack)
            desc = []
            for name, bad in missing.items():
                desc.append(f"{name}={len(objects) - len(bad)}/{len(objects)}")
                if bad:
                    missing_all.append(f"{label}/{sub} {name} first missing {bad[0]}")
            print(f"[FILES] {label}/{sub} {' '.join(desc)} | {root}", flush=True)
            entries[label, sub] = pairs
    if missing_all:
        raise FileNotFoundError("Incomplete paired cohort. " + " | ".join(missing_all))
    return entries


def normalized(points, kind):
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite surface points [N,3]")
    span = np.ptp(p, axis=0)
    if span.max() <= 0:
        raise ValueError("Degenerate mesh sample")
    if kind == "axis":
        return (p - p.min(0)) / (span + 1e-6)
    return (p - (p.max(0) + p.min(0)) * 0.5) / span.max()


def distances(pred, truth, emd):
    """Symmetric squared CD and uniform Euclidean EMD in legacy x100 units."""
    from scipy.spatial.distance import cdist
    from scipy.optimize import linear_sum_assignment

    x, tx = pred
    y, ty = truth
    cd = np.square(tx.query(y)[0]).mean() + np.square(ty.query(x)[0]).mean()
    values = {"CD": float(cd * 100)}
    if emd:
        # Equal numbers of equally weighted samples make exact OT an assignment.
        if len(x) != len(y):
            raise ValueError("Uniform EMD requires equal sample counts")
        d = cdist(x, y, metric="euclidean")
        i, j = linear_sum_assignment(d)
        values["EMD"] = float(d[i, j].mean() * 100)
    return values


def cloud(points, kind):
    from scipy.spatial import cKDTree

    a = normalized(points, kind)
    return a, cKDTree(a)


def rank(distances, true_ix):
    """Average ranks and fractional R@1 for exact ties, no order-based wins."""
    d = np.asarray(distances, dtype=float)
    if d.size < 2 or not np.isfinite(d).all():
        raise ValueError("Nonfinite or incomplete gallery")
    target = d[true_ix]
    ties = int(np.sum(d == target))
    ahead = int(np.sum(d < target))
    other = np.delete(d, true_ix).min()
    return dict(
        target_x100=float(target),
        nearest_other_x100=float(other),
        margin_x100=float(other - target),
        rank=1 + ahead + (ties - 1) / 2,
        r1=0.0 if ahead else 1.0 / ties,
        chance=1.0 / len(d),
        chance_rank=(len(d) + 1.0) / 2,
    )


def score(a, evaluator, entries, objects, groups):
    kinds = ["axis", "isotropic"] if a.normalization == "both" else [a.normalization]
    distances_all, scores = [], []
    files = next(iter(entries.values()))
    for syn, ids in groups.items():
        print(f"[CATEGORY] {syn} | {len(ids)} candidates per query", flush=True)
        # Index from the original test order, even when the split is interleaved.
        gt = {
            i: evaluator.sample_points(files[i][1], a.samples, a.seed + 2 * i + 1)
            for i in ids
        }
        references = {k: [cloud(gt[i], k) for i in ids] for k in kinds}
        for (label, sub), pairs in entries.items():
            if a.emd:
                print(f"[EMD] {syn} {label} {sub}", flush=True)
            for idx, i in enumerate(ids):
                sample = evaluator.sample_points(pairs[i][0], a.samples, a.seed + 2 * i)
                for k in kinds:
                    pred = cloud(sample, k)
                    key = dict(
                        run=label,
                        subject=sub,
                        normalization=k,
                        synset=syn,
                        uid=objects[i][1],
                    )
                    gallery = [
                        distances(pred, target, a.emd) for target in references[k]
                    ]
                    for j, values in zip(ids, gallery):
                        distances_all.append(
                            dict(
                                **key,
                                gt_uid=objects[j][1],
                                same_uid=int(i == j),
                                **{m + "_x100": v for m, v in values.items()},
                            )
                        )
                    for metric in gallery[0]:
                        values = [d[metric] for d in gallery]
                        scores.append(
                            dict(
                                **key,
                                metric=metric,
                                candidates=len(ids),
                                **rank(values, idx),
                            )
                        )
    return distances_all, scores


MEASURES = (
    "target_x100",
    "nearest_other_x100",
    "margin_x100",
    "rank",
    "r1",
    "chance",
    "chance_rank",
)


def aggregate(rows, by):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in by)].append(row)
    return [
        dict(
            **dict(zip(by, key)),
            n=len(items),
            **{m: float(np.mean([r[m] for r in items])) for m in MEASURES},
        )
        for key, items in grouped.items()
    ]


def contrasts(rows, groups, objects, subjects, seed, draws):
    """Aggregate paired differences over subjects first. Hold each gallery fixed."""
    lookup = defaultdict(dict)
    for r in rows:
        key = (r["normalization"], r["metric"], r["run"])
        lookup[key][r["uid"], r["subject"]] = [r[f] for f in MEASURES]
    rng = np.random.default_rng(seed)
    n = len(objects)
    counts = np.zeros((draws, n), dtype=np.float64)
    for ids in groups.values():
        counts[:, ids] = rng.multinomial(
            len(ids), [1 / len(ids)] * len(ids), size=draws
        )
    counts /= n
    scores = {}
    for key, d in lookup.items():
        scores[key] = np.asarray(
            [[d[uid, sub] for sub in subjects] for _, uid in objects]
        ).mean(axis=1)
    rows_out = []
    for key1, key2 in combinations(scores, 2):
        if key1[:2] != key2[:2]:
            continue
        kind, metric, first = key1
        second = key2[2]
        delta = scores[key2] - scores[key1]
        lo, hi = np.quantile(counts @ delta, [0.025, 0.975], axis=0)
        for j, field in enumerate(MEASURES):
            if field.startswith("chance"):
                continue
            rows_out.append(
                dict(
                    normalization=kind,
                    metric=metric,
                    first=first,
                    second=second,
                    measure=field,
                    n_uids=n,
                    n_subjects=len(subjects),
                    second_minus_first=float(delta[:, j].mean()),
                    lo95=float(lo[j]),
                    hi95=float(hi[j]),
                )
            )
    return rows_out


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def link_input(path, label, roots, subjects, objects):
    import io

    if label not in roots:
        raise ValueError("--link-run must match an existing --run label")
    path = path / "protocol.json" if path.is_dir() else path
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as z:
            entry = next(
                n
                for n in z.namelist()
                if Path(n).name == "protocol.json" and "__MACOSX" not in Path(n).parts
            )
            p = json.loads(z.read(entry))
            raw = z.read(entry[: -len("protocol.json")] + "intervention_per_uid.csv")
    else:
        p = json.loads(path.read_bytes())
        raw = (path.parent / "intervention_per_uid.csv").read_bytes()
    for s in subjects:
        meta = p["export_manifests"][s]
        manifest = roots[label][s].parent / "manifest.json"
        if not manifest.exists():
            raise ValueError(
                f"Cannot check the linked run at {manifest}. Remove --link-run to score meshes only."
            )
        gen = json.loads(manifest.read_bytes())
        if any(
            gen.get(k) != meta[v]
            for k, v in [
                ("decoder", "decoder"),
                ("subject", "subject"),
                ("variant", "mode"),
                ("step", "step"),
                ("uids", "uids"),
            ]
        ):
            raise ValueError(f"Wrong model, UID order, step, or subject in {manifest}")
    index = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        if row["intervention"] != "full" or row["subject"] not in subjects:
            continue
        key = (row["subject"], row["synset"], row["uid"])
        if key in index:
            raise ValueError(f"Duplicate feature row {key}")
        index[key] = {
            m: float(row[m])
            for m in (
                "within_cls_R1",
                "within_res_R1",
                "cls_cos",
                "glob_mse",
                "res_mse",
            )
        }
        if not np.isfinite(list(index[key].values())).all():
            raise ValueError(f"Invalid features at {key}")
    if set(index) != {(s, c, u) for s in subjects for c, u in objects}:
        raise ValueError(
            "Linked features do not cover exactly the specified test cohort"
        )
    return index


def link_results(rows, label, features):
    """Descriptive relationships with subject and synset matched, not independent samples."""
    from scipy.stats import rankdata

    data = defaultdict(list)
    for row in rows:
        if row["run"] == label:
            feat = features[row["subject"], row["synset"], row["uid"]]
            data[row["normalization"], row["metric"]].append({**row, **feat})
    details = []
    summary = []
    for (norm, metric), block in data.items():
        details.extend(block)
        groups = defaultdict(list)
        for i, r in enumerate(block):
            groups[r["subject"], r["synset"]].append(i)
        for key in ("within_cls_R1", "within_res_R1", "cls_cos", "glob_mse", "res_mse"):
            x = np.array([r[key] for r in block])
            correct = np.array([r["r1"] for r in block])

            def rate(mask):
                return float(correct[mask].mean()) if mask.any() else None

            binary = key.endswith("_R1")
            d = dict(
                run=label,
                normalization=norm,
                metric=metric,
                feature=key,
                n=len(x),
                feature_hits=int((x == 1).sum()) if binary else None,
                feature_misses=int((x == 0).sum()) if binary else None,
                geo_r1_if_hit=rate(x == 1) if binary else None,
                geo_r1_if_miss=rate(x == 0) if binary else None,
            )
            for target in ("target_x100", "margin_x100", "rank"):
                y = np.array([r[target] for r in block])
                cor = []
                for ids in groups.values():
                    if np.ptp(x[ids]) > 0 and np.ptp(y[ids]) > 0:
                        cor.append(
                            np.corrcoef(rankdata(x[ids]), rankdata(y[ids]))[0, 1]
                        )
                d["spearman_" + target] = np.mean(cor) if cor else None
                d["groups_" + target] = len(cor)
            summary.append(d)
    return details, summary


def run(a):
    import evaluate

    requested, objects, groups, digest = cohort(a.protocol, a.subs)
    if a.scan_root:
        return inventory(evaluate, a.scan_root, requested, objects)
    import scipy
    import trimesh
    from scipy.spatial import cKDTree
    from scipy.optimize import linear_sum_assignment

    if not callable(cKDTree) or not callable(linear_sum_assignment):
        raise ImportError("SciPy spatial and optimization modules are required")
    if "seed" not in inspect.signature(trimesh.sample.sample_surface).parameters:
        raise ImportError(
            "Need trimesh>=4.4 with deterministic sample_surface(seed=...)"
        )
    if not all(hasattr(evaluate, f) for f in ("sample_points", "mesh_inputs")):
        raise ImportError(
            f"Use the project evaluate.py beside this script. Found {evaluate.__file__}"
        )
    subjects, records = select_subjects(a, evaluate, requested, objects)
    roots = resolve(a.run, subjects)
    linked = (
        link_input(a.protocol, a.link_run, roots, subjects, objects)
        if a.link_run
        else None
    )
    print(
        f"[CHECK] {len(subjects)} subjects | {len(objects)} test UIDs | "
        f"{len(groups)} categories | {sum(len(g) ** 2 for g in groups.values()) * len(subjects)} pairs/run"
    )
    with ExitStack() as stack:
        entries = inputs(evaluate, roots, a.gt_mesh, objects, stack)
        if a.check:
            print("[OK] Imports and files checked only. No sampling or scoring.")
            return None
        all_rows, rows = score(a, evaluate, entries, objects, groups)
    keys = ["run", "normalization", "metric"]
    summary = aggregate(rows, keys)
    output = a.out / datetime.now().strftime("geometry_%Y%m%d_%H%M%S_%f")
    output.mkdir(exist_ok=False, parents=True)
    write_csv(output / "subject_coverage.csv", records)
    if linked:
        points, report = link_results(rows, a.link_run, linked)
        write_csv(output / "feature_geometry_uid.csv", points)
        write_csv(output / "feature_geometry.csv", report)
    write_csv(output / "distances.csv", all_rows)
    write_csv(output / "per_uid.csv", rows)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "by_subject.csv", aggregate(rows, keys + ["subject"]))
    write_csv(output / "by_class.csv", aggregate(rows, keys + ["synset"]))
    write_csv(
        output / "by_subject_class.csv", aggregate(rows, keys + ["subject", "synset"])
    )
    if len(roots) > 1:
        write_csv(
            output / "paired.csv",
            contrasts(rows, groups, objects, subjects, a.seed, a.draws),
        )
    info = dict(
        status="complete",
        source_protocol_sha256=digest,
        args=vars(a),
        requested_subjects=requested,
        excluded_subjects=[s for s in requested if s not in subjects],
        subjects=subjects,
        test_keys=["/".join(k) for k in objects],
        roots=roots,
        python=sys.version,
        evaluate=evaluate.__file__,
        numpy=np.__version__,
        trimesh=trimesh.__version__,
        scipy=scipy.__version__,
        sampling="test_keys index i, pred seed + 2*i, GT seed + 2*i + 1, common GT gallery",
        normalization="axis = legacy min-max per axis + 1e-6. isotropic = box centered longest side",
        retrieval="same-synset candidates only. Fractional best ties, average rank, positive margin favors target",
        intervals="Second minus first, percentile bootstrap stratified by class, subjects grouped per UID, fixed gallery",
    )
    (output / "protocol.json").write_text(
        json.dumps(info, indent=2, default=str), encoding="utf-8"
    )
    for r in summary:
        print(
            f"[{r['run']} {r['normalization']} {r['metric']}] "
            f"R@1 {r['r1']:.4f} | rank {r['rank']:.3f} | margin x100 {r['margin_x100']:.5f}"
        )
    print("[OK]", output)
    return output


if __name__ == "__main__":
    try:
        run(options())
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OSError,
        ImportError,
        BadZipFile,
        RuntimeError,
    ) as e:
        raise SystemExit(f"[GEOMETRY ERROR] {e}") from e
