"""Read-only V15-Base diagnostics. Saved features use NumPy only.
--replay adds frozen decoder interventions, never new meshes, training, or Bank writes.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile, BadZipFile

import numpy as np

METRICS = ("glob_mse", "res_mse", "cls_cos", "cls_R1", "within_cls_R1", "within_res_R1")
LAYERS = (
    "bank_profile",
    "subject_features",
    "semantic_memory",
    "decoder_memory",
    "dino_cls",
)


def need(valid, why):
    if not valid:
        raise ValueError(why)


def write_table(path, records):
    records = list(records)
    need(records, f"No results for {path}")
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def clean(x):
    return bool(re.fullmatch(r"[A-Za-z0-9][\w.-]*", x))


def load_report(src):
    if src.name == "protocol.json":
        src = src.parent
    if src.is_dir():

        def read(fn):
            return (src / fn).read_bytes()
    else:
        need(src.is_file(), f"Missing diagnostics folder or zip: {src}")
        with ZipFile(src) as z:
            files = [
                n
                for n in z.namelist()
                if n.split("/")[-1] == "protocol.json" and "__MACOSX/" not in n
            ]
        need(len(files) == 1, "Select one diagnostic report with protocol.json")
        prefix = files[0][: -len("protocol.json")]

        def read(fn):
            with ZipFile(src) as z:
                return z.read(prefix + fn)

    p = json.loads(read("protocol.json").decode("utf-8-sig"))
    need(
        p["status"] == "complete"
        and p["options"]["mode"] == "v15base"
        and p.get("v15_phase") in (2, 3),
        "Use a completed V15-Base semantic-phase diagnostic with --ablate --save-features",
    )
    subjects = p["subjects"]
    refs = p["fit_keys"]
    keys = p["test_keys"]
    need(
        len(set(subjects)) == len(subjects) >= 2 and all(clean(s) for s in subjects),
        "Invalid subjects",
    )
    need(
        all(
            len(k.split("/")) == 2 and all(clean(j) for j in k.split("/"))
            for k in keys + refs
        ),
        "Invalid keys",
    )
    labels = np.array([k.split("/")[0] for k in keys])
    uids = [k.split("/")[1] for k in keys]
    all_ids = uids + [k.split("/")[1] for k in refs] + p.get("val_uids", [])
    need(len(all_ids) == len(set(all_ids)), "Duplicate or overlapping UID")
    names, counts = np.unique(labels, return_counts=True)
    need(
        len(names) >= 2 and counts.min() >= 2,
        "Need at least two categories and two candidates per category",
    )
    fields = {}
    for sub in subjects:
        m = p["export_manifests"][sub]
        need(
            m["uids"] == uids
            and m["subject"] == sub
            and m["mode"] == "v15base"
            and m["step"] == p["options"]["steps"]
            and m["bank"] == p["bank_hash"],
            f"Mismatched export {sub}",
        )
        with np.load(io.BytesIO(read(sub + "_features.npz")), allow_pickle=False) as f:
            need(
                list(f["uids"]) == uids
                and list(f["synsets"]) == list(labels)
                and list(f["refs"]) == refs,
                f"UID or reference mismatch for {sub}",
            )
            for name in LAYERS + ("bank_match", "bank_weights"):
                a = f[name].astype(np.float32)
                need(
                    a.ndim == 2 and len(a) == len(keys) and np.isfinite(a).all(),
                    f"Invalid {sub} {name}",
                )
                fields.setdefault(name, []).append(a)
    X = {k: np.stack(v) for k, v in fields.items()}
    need(
        X["bank_profile"].shape[-1] == len(refs), "Profile dimension differs from Bank"
    )
    scores = {}
    for row in csv.DictReader(
        io.StringIO(read("intervention_per_uid.csv").decode("utf-8-sig"))
    ):
        arm = row["intervention"]
        s = subjects.index(row["subject"])
        i = uids.index(row["uid"])
        need(labels[i] == row["synset"], "Incorrect label")
        vals = scores.setdefault(
            arm, np.full((len(subjects), len(keys), len(METRICS)), np.nan)
        )
        need(np.isnan(vals[s, i]).all(), f"Duplicate {arm} row")
        vals[s, i] = [float(row[j]) for j in METRICS]
    need(
        "full" in scores and all(np.isfinite(a).all() for a in scores.values()),
        "Incomplete interventions",
    )
    return p, labels, uids, X, scores


def unit(x):
    d = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(d, 1e-30)


def hit(sim, target):
    tied = sim == sim.max(axis=-1, keepdims=True)
    return np.take_along_axis(tied, np.asarray(target)[..., None], axis=-1)[
        ..., 0
    ] / tied.sum(axis=-1)


def descriptives(X, labels, w):
    # Descriptive only. No test-derived mean from this analysis is used as a training mean.
    S, N = X["bank_profile"].shape[:2]
    groups = [np.flatnonzero(labels == lab) for lab in np.unique(labels)]
    out = []
    for name in LAYERS:
        x = X[name].astype(np.float64)
        xc = x - x.mean((0, 1), keepdims=True)
        total = (xc**2).sum()
        need(total > 0, f"No variation in {name}")
        sub = N * (xc.mean(axis=1) ** 2).sum() / total
        uid = S * (xc.mean(axis=0) ** 2).sum() / total
        cat = (
            sum(S * len(g) * (xc[:, g].mean(axis=(0, 1)) ** 2).sum() for g in groups)
            / total
        )
        hits = []
        for g in groups:
            mu = unit(x[:, labels != labels[g[0]]].mean(axis=1))
            prob = unit(x[:, g]) @ mu.T
            hits.append(
                hit(prob, np.broadcast_to(np.arange(S)[:, None], (S, len(g)))).ravel()
            )
        z = unit(x - x.mean(axis=1, keepdims=True))
        pairs = []
        for q in range(S):
            for r in range(S):
                if q == r:
                    continue
                sim = np.where(
                    labels[:, None] == labels[None, :], z[q] @ z[r].T, -np.inf
                )
                pairs.append(hit(sim, np.arange(N)))
        ordered_hits = np.mean(pairs, axis=0)
        lo, hi = np.quantile(w @ ordered_hits, [0.025, 0.975])
        out.append(
            dict(
                layer=name,
                subject_fraction=sub,
                category_fraction=cat,
                shared_uid_within_category_fraction=uid - cat,
                interaction_and_error=1 - sub - uid,
                subject_R1_leave_category_out=np.concatenate(hits).mean(),
                subject_chance=1 / S,
                cross_subject_within_uid_R1=np.mean(pairs),
                fixed_gallery_uid_lo95=lo,
                fixed_gallery_uid_hi95=hi,
                within_uid_chance=len(groups) / N,
            )
        )
    return out


def bootstrap(labels, n, seed):
    rng = np.random.default_rng(seed)
    w = np.zeros((n, len(labels)), np.float64)
    for lab in np.unique(labels):
        g = np.flatnonzero(labels == lab)
        w[:, g] = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=n)
    return w / len(labels)


def summarize(scores, labels, subs, uids, out, prefix, w):
    full = scores["full"]
    summary = []
    ci = []
    details = []
    for arm, v in scores.items():
        need(np.isfinite(v).all(), f"Nonfinite result at {arm}")
        for subject, arr in [("MEAN", v)] + [
            (sub, v[i : i + 1]) for i, sub in enumerate(subs)
        ]:
            summary.append(
                dict(
                    intervention=arm,
                    subject=subject,
                    n=arr.shape[0] * arr.shape[1],
                    **dict(zip(METRICS, arr.mean((0, 1)))),
                )
            )
        for s, sub in enumerate(subs):
            for i, uid in enumerate(uids):
                details.append(
                    dict(
                        intervention=arm,
                        subject=sub,
                        synset=labels[i],
                        uid=uid,
                        **dict(zip(METRICS, v[s, i])),
                    )
                )
        if arm == "full":
            continue
        delta = (v - full).mean(axis=0)
        bounds = np.quantile(w @ delta, [0.025, 0.975], axis=0)
        for j, metric in enumerate(METRICS):
            ci.append(
                dict(
                    intervention=arm,
                    metric=metric,
                    delta_vs_full=delta[:, j].mean(),
                    lo95=bounds[0, j],
                    hi95=bounds[1, j],
                    n_uid=len(labels),
                    draws=len(w),
                )
            )
    write_table(out / (prefix + "_summary.csv"), summary)
    write_table(out / (prefix + "_per_uid.csv"), details)
    if ci:
        write_table(out / (prefix + "_paired.csv"), ci)
    direct = []
    for first, second in (
        ("swap_semantic", "swap_profile"),
        ("grand_mean", "subject_mean"),
        ("other_subject_mean", "other_subject_delta"),
        ("different_class", "same_class"),
        ("same_class", "subject_mean"),
        ("no_profile", "zero_input"),
    ):
        if first not in scores or second not in scores:
            continue
        diff = (scores[first] - scores[second]).mean(axis=0)
        lo, hi = np.quantile(w @ diff, [0.025, 0.975], axis=0)
        for j, metric in enumerate(METRICS):
            direct.append(
                dict(
                    first=first,
                    second=second,
                    metric=metric,
                    first_minus_second=diff[:, j].mean(),
                    lo95=lo[j],
                    hi95=hi[j],
                    n_uid=len(labels),
                )
            )
    if direct:
        write_table(out / (prefix + "_contrasts.csv"), direct)


def retention(scores, w):
    """Relative benefit of the train-only mean. Do not divide by an unstable/no benefit contrast."""
    for m in ("glob_mse", "res_mse"):
        j = METRICS.index(m)
        base, full, mean = (
            scores[key][:, :, j].mean(axis=0)
            for key in ("no_profile", "full", "subject_mean")
        )
        den = base - full
        num = base - mean
        den_draws = w @ den
        stable = bool(np.quantile(den_draws, 0.025) > 0 and den.mean() > 0)
        ratio = None
        low = high = None
        if stable:
            ratio = num.mean() / den.mean()
            positive = den_draws > 0
            low, high = np.quantile(
                (w @ num)[positive] / den_draws[positive], [0.025, 0.975]
            )
        yield dict(
            metric=m,
            full=full.mean(),
            subject_mean=mean.mean(),
            no_profile=base.mean(),
            benefit=den.mean(),
            mean_benefit=num.mean(),
            stable=stable,
            retained=ratio,
            lo95=low,
            hi95=high,
        )


def fingerprint(paths):
    h = hashlib.sha256()
    for path in paths:
        h.update(path.name.encode())
        h.update(path.stat().st_size.to_bytes(8, "little"))
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


def jsonfile(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def cached_train(args, p, manifest):
    bank = jsonfile(args.checkpoint.parent / "roi_bank/bank.json")
    sig = hashlib.sha256(
        json.dumps(bank, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    need(sig == manifest["bank"], "Training bank metadata mismatch")
    refs = p["fit_keys"]
    ordered = sorted(refs + manifest["settings"].get("held", []))
    index = {k: i for i, k in enumerate(ordered)}
    order = np.array([index[k] for k in refs])
    folder = args.train_cache or args.checkpoint.parent.parent.parent / "v15_vit_cache"
    sources = []
    for sub in p["subjects"]:
        info = bank["inputs"]["frames"][sub]
        need(
            re.fullmatch(r"[0-9a-f]{64}", info["source"]), "Unexpected cache signature"
        )
        path = folder / (sub + "-" + info["source"]) / "tokens.npy"
        need(
            path.is_file(),
            f"Missing verified training cache: {path}. Set --train-cache or use --mean-source loco for exploratory analysis.",
        )
        ready = jsonfile(path.parent / "ready.json")
        need(
            ready["keys"] == ordered
            and ready["sha256"] == info["tokens"] == fingerprint([path]),
            f"Train cache contents do not match {sub}",
        )
        arr = np.load(str(path), mmap_mode="r", allow_pickle=False)
        need(
            arr.shape == (len(ordered), 6, 257, 1024) and arr.dtype == np.float16,
            f"Invalid cache {path}",
        )
        sources.append(arr)
    return sources, order


def restore(args, p, uids):
    import torch
    from train.v15_model import V15Model

    args.checkpoint = (
        args.checkpoint or Path(p["root"]) / f"decoder_{p['options']['steps']}.pt"
    )
    args.gt_dino = args.gt_dino or Path(p["gt_dino"])
    digest = fingerprint([args.checkpoint])
    need(
        all(d["decoder"] == digest for d in p["export_manifests"].values()),
        "Checkpoint hash mismatch",
    )
    need(
        fingerprint([args.gt_dino / (uid + ".npy") for uid in uids])
        == p["test_dino_hash"],
        "Wrong test DINO or UID order",
    )
    b = torch.load(str(args.checkpoint), map_location="cpu", weights_only=True)
    manifest = b["manifest"]
    spec = manifest["settings"]
    state = b["model"]
    need(
        b["step"] == p["options"]["steps"]
        and b["phase"] == p["v15_phase"]
        and spec["variant"] == "base"
        and spec["refs"] == p["fit_keys"]
        and spec["subjects"] == p["subjects"]
        and manifest["bank"] == p["bank_hash"]
        and manifest["targets"]["dino"] == p["training_dino_hash"],
        "Checkpoint does not match the saved V15-Base report",
    )
    model = V15Model(
        "base",
        spec["subjects"],
        spec["refs"],
        state["masks"],
        width=state["query"].shape[-1],
        queries=state["query"].shape[1],
        bank_c=state["bank_lin.weight"].shape[0],
        vit_lin=state["readout.0.spatial.0.weight"].shape[0],
    )
    model.load_state_dict(state, strict=True)
    need(bool(model.bank_ok.all()), "Incomplete checkpoint bank")
    model = model.eval().requires_grad_(False).to(args.device)
    return model, manifest


def train_mean(model, sources, order, phase, device, bs):
    import torch

    res = []
    for s, arr in enumerate(sources):
        values = []
        for start in range(0, len(order), bs):
            block = order[start : start + bs]
            x = torch.from_numpy(arr[block]).to(device, dtype=torch.float32)
            indices = torch.arange(start, start + len(x), device=device)
            ss = torch.full_like(indices, s)
            pairs = model._pairs(ss, indices)
            cur, match, _ = model._features(x, ss, pairs, seeding=True)
            profile, _, weights, _ = model._profiles(cur, match, ss, indices, phase)
            need(
                bool((weights.gather(1, indices[:, None]) == 0).all()),
                "Self reference was not excluded",
            )
            values.append(profile.cpu().numpy())
        res.append(np.concatenate(values).mean(axis=0, dtype=np.float64))
        print(
            f"[TRAIN CACHE] read only, subject {s + 1}/{len(sources)}, {len(order)} fit UIDs",
            flush=True,
        )
    return np.stack(res).astype(np.float32)[:, None, :]


def arms(prof, mu, labels, seed, quick):
    S, N, K = prof.shape
    mean = np.broadcast_to(mu, prof.shape)
    centered = prof - mean
    groups = [np.flatnonzero(labels == lab) for lab in np.unique(labels)]
    need(
        len(set(map(len, groups))) == 1,
        "This balanced swap protocol needs equal gallery sizes",
    )
    rng = np.random.default_rng(seed)
    groups = np.stack([rng.permutation(g) for g in groups])
    groups = groups[rng.permutation(len(groups))]

    def task(name, j, source, donor=None):
        return name, j, source, donor

    yield task("full", 0, prof)
    yield task("no_profile", 0, None)
    yield task("zero_input", 0, np.zeros_like(prof))
    yield task("subject_mean", 0, mean)
    yield task(
        "grand_mean", 0, np.broadcast_to(mean.mean(axis=0, keepdims=True), prof.shape)
    )
    yield task("centered", 0, centered)
    yield task("grand_plus_centered", 0, mean.mean(axis=0, keepdims=True) + centered)
    for name, count, axis in [
        ("same_class", groups.shape[1], 1),
        ("different_class", len(groups), 0),
    ]:
        for j in range(1, 2 if quick else count):
            perm = np.arange(N)
            perm[groups] = np.roll(groups, j, axis=axis)
            need(
                (perm != np.arange(N)).all()
                and ((labels[perm] == labels) == (axis == 1)).all(),
                "Invalid swap",
            )
            yield task(name, j, prof[:, perm], (np.arange(S), perm))
    for j in range(1, S):
        donor = np.roll(np.arange(S), j)
        yield task(
            "other_subject_mean", j, mean[donor] + centered, (donor, np.arange(N))
        )
        yield task("other_subject_same_uid", j, prof[donor], (donor, np.arange(N)))
        yield task(
            "other_subject_delta", j, mean + centered[donor], (donor, np.arange(N))
        )


def memory(model, sem, profile):
    m = sem + model.type_emb
    if profile is not None:
        g, b = model.film(model.subj_proj(profile)).chunk(2, -1)
        m = m * (1 + g) + b
    return m


def decode(model, mem):
    if hasattr(model, "decode_memory"):
        h, _ = model.decode_memory(mem)
    else:
        h = model.query.expand(len(mem), -1, -1)
        for layer in model.dec:
            h = layer(h, mem[:, None])
    return model.tok_out(h).half().float()


def replay(args, p, labels, uids, X, saved):
    import torch
    import torch.nn.functional as F
    from train.g33_feat import read_dino

    need(
        not args.device.startswith("cuda") or torch.cuda.is_available(),
        "CUDA unavailable. Use --device cpu.",
    )
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
        torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        model, meta = restore(args, p, uids)
        cache = cached_train(args, p, meta) if args.mean_source == "train" else None
        S, N, K = X["bank_profile"].shape
        subjects = p["subjects"]
        need(
            len(np.unique(labels, return_counts=True)[1].tolist()) >= 2,
            "Insufficient classes",
        )
        groups = [np.flatnonzero(labels == lab) for lab in np.unique(labels)]
        need(
            len(set(map(len, groups))) == 1,
            "This swap protocol expects equal category sizes",
        )
        need(model.query.size(1) == 1374, "Expected DINOv2 with registers")
        if args.check:
            for uid in uids:
                read_dino(args.gt_dino / (uid + ".npy"), mmap=True)
            return
        if cache is not None:
            mu = train_mean(model, *cache, p["v15_phase"], args.device, args.fit_batch)
        else:
            print(
                "[LOCO] Exploratory test means. The entire query category is excluded.",
                flush=True,
            )
            mu = np.empty_like(X["bank_profile"])
            for group in groups:
                mu[:, group] = X["bank_profile"][:, labels != labels[group[0]]].mean(
                    axis=1, keepdims=True
                )
        need(np.isfinite(mu).all(), "Invalid mean profile")
        jobs = list(arms(X["bank_profile"], mu, labels, args.seed, args.quick))

        def dev(arr):
            return torch.as_tensor(
                np.array(arr, copy=True), device=args.device, dtype=torch.float32
            )

        sem = dev(X["semantic_memory"])
        memories = []
        checks = []
        # Validate against the archived memory before the first intervention.
        for arm, j, profile, donor in jobs:
            mem = memory(model, sem, None if profile is None else dev(profile))
            need(torch.isfinite(mem).all().item(), f"Non-finite decoder input in {arm}")
            if arm == "full":
                for s, sub in enumerate(subjects):
                    err = float(
                        np.sqrt(
                            np.mean(
                                (mem[s].cpu().numpy() - X["decoder_memory"][s]) ** 2
                            )
                        )
                    )
                    need(
                        err < 0.001, f"Memory replay mismatch for {sub}, RMSE={err:.6f}"
                    )
                    checks.append(dict(subject=sub, memory_rmse=err))
            memories.append(mem)
        # Test GT is only used below to score each held-out query with a fixed gallery.
        gt_cls = dev(
            np.stack(
                [
                    read_dino(args.gt_dino / f"{uid}.npy", mmap=True)[0].copy()
                    for uid in uids
                ]
            )
        )
        gt_cls = F.normalize(gt_cls, dim=1)
        score = np.zeros((len(jobs), S, N, len(METRICS)), dtype=np.float64)
        cls_sq = np.zeros(S)
        for gi, g in enumerate(groups):
            gt = dev(np.stack([read_dino(args.gt_dino / f"{uids[i]}.npy") for i in g]))
            patch = gt[:, 5:] - gt[:, 5:].mean(1, keepdim=True)
            need(bool((patch.flatten(1).norm(dim=1) > 0).all()), "Zero GT patch norm")
            gallery = F.normalize(patch.flatten(1), dim=1)
            for s, sub in enumerate(subjects):
                for r, mem in enumerate(memories):
                    for start in range(0, len(g), args.batch_size):
                        ids = g[start : start + args.batch_size]
                        new = decode(model, mem[s, ids.tolist()])
                        if r == 0:
                            cls_sq[s] += float(
                                (new[:, 0] - dev(X["dino_cls"][s, ids]))
                                .square()
                                .mean(1)
                                .sum()
                            )
                        diff = new - gt[start : start + len(ids)]
                        mean = diff[:, 5:].mean(1, keepdim=True)
                        glob = torch.cat((diff[:, :5], mean), 1).square().mean((1, 2))
                        res = (diff[:, 5:] - mean).square().mean((1, 2))
                        cls = F.normalize(new[:, 0], dim=1) @ gt_cls.T
                        f = new[:, 5:] - new[:, 5:].mean(1, keepdim=True)
                        psim = F.normalize(f.flatten(1), dim=1) @ gallery.T

                        def hits(a, n):
                            tied = a == a.amax(1, keepdim=True)
                            return tied[
                                torch.arange(len(ids), device=a.device), n
                            ].float() / tied.sum(1)

                        idx = torch.as_tensor(ids, device=args.device)
                        loc = torch.arange(start, start + len(ids), device=args.device)
                        cos = cls[torch.arange(len(ids), device=args.device), idx]
                        score[r, s, ids] = (
                            torch.stack(
                                (
                                    glob,
                                    res,
                                    cos,
                                    hits(cls, idx),
                                    hits(cls[:, g.tolist()], loc),
                                    hits(psim, loc),
                                ),
                                1,
                            )
                            .cpu()
                            .numpy()
                        )
            print(
                f"[REPLAY] {gi + 1}/{len(groups)} | {labels[g[0]]} | {len(jobs)} conditions incl. donors",
                flush=True,
            )
        for s, check in enumerate(checks):
            err = (cls_sq[s] / N) ** 0.5
            e = np.abs(score[0, s, :, :2] - saved["full"][s, :, :2]).max()
            check.update(
                cls_rmse=err,
                max_abs_mse_diff=float(e),
                patch_R1_disagreements=int(
                    np.sum(abs(score[0, s, :, -1] - saved["full"][s, :, -1]) > 1e-6)
                ),
            )
            need(
                err <= 0.01 and e <= 0.002,
                f"Replay mismatch {check}. Check report, weights and device.",
            )
        counts = {}
        result = {}
        donor_rows = []
        for r, (arm, j, profile, donor) in enumerate(jobs):
            if arm not in result:
                result[arm] = np.zeros_like(score[0])
                counts[arm] = 0
            result[arm] += score[r]
            counts[arm] += 1
            if donor:
                ss, order = donor
                for s, sub in enumerate(subjects):
                    for i, uid in enumerate(uids):
                        donor_rows.append(
                            dict(
                                intervention=arm,
                                round=j,
                                subject=sub,
                                uid=uid,
                                donor_subject=subjects[ss[s]],
                                donor_uid=uids[order[i]],
                                **dict(zip(METRICS, score[r, s, i])),
                            )
                        )
        return {k: v / counts[k] for k, v in result.items()}, checks, donor_rows, counts


def options(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--protocol",
        type=Path,
        required=True,
        help="V15-Base diagnostics directory, protocol.json or original ZIP",
    )
    ap.add_argument("--out", type=Path, help="Parent for timestamped CSV reports")
    ap.add_argument(
        "--check",
        action="store_true",
        help="Verify required inputs, do not score or write",
    )
    ap.add_argument(
        "--replay", action="store_true", help="Run frozen decoder interventions in RAM"
    )
    ap.add_argument(
        "--checkpoint", type=Path, help="decoder_20000.pt (default from protocol)"
    )
    ap.add_argument(
        "--gt-dino",
        type=Path,
        help="Existing FP16 test features (default from protocol)",
    )
    ap.add_argument(
        "--train-cache",
        type=Path,
        help="Existing training ViT cache; never created by this script",
    )
    ap.add_argument(
        "--mean-source",
        choices=("train", "loco"),
        default="train",
        help="train = self-excluded training queries, loco = test except current class (exploratory only)",
    )
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--fit-batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument(
        "--quick",
        action="store_true",
        help="Only one same-class and one different-class donor per UID",
    )
    a = ap.parse_args(argv)
    if not a.check and a.out is None:
        ap.error("Set --out")
    if not a.replay and (
        a.quick
        or a.train_cache
        or a.checkpoint
        or a.gt_dino
        or a.mean_source != "train"
    ):
        ap.error("Set --replay with replay-only arguments")
    if min(a.gpu, a.seed) < 0 or min(a.batch_size, a.fit_batch, a.draws) < 1:
        ap.error("Invalid counts")
    if a.train_cache and a.mean_source == "loco":
        ap.error("Select --train-cache or --mean-source loco, not both.")
    if a.device == "cuda":
        a.device = f"cuda:{a.gpu}"
    return a


def main(a):
    p, labels, uids, x, scores = load_report(a.protocol)
    print(
        f"[INPUT] V15-Base step {p['options']['steps']} | {len(p['subjects'])} subjects | {len(uids)} UIDs",
        flush=True,
    )
    if a.replay:
        result = replay(a, p, labels, uids, x, scores)
    if a.check:
        print("[OK] Input check only. No metrics or artifacts created.")
        return
    w = bootstrap(labels, a.draws, a.seed)
    desc = descriptives(x, labels, w)
    out = a.out / datetime.now().strftime("profile_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    write_table(out / "identity.csv", desc)
    summarize(scores, labels, p["subjects"], uids, out, "saved", w)
    info = dict(
        status="complete",
        options=vars(a),
        subjects=p["subjects"],
        step=p["options"]["steps"],
        test_keys=p["test_keys"],
        bank_hash=p["bank_hash"],
        test_dino_hash=p["test_dino_hash"],
        intervals="Fixed gallery. Paired arm minus full, resample UIDs within class with all subjects.",
        identity="Leave one category out for subject centroids. Within-class UID retrieval across ordered subject pairs after centering by test subject. Descriptive only.",
        replay="off",
    )
    if a.replay:
        new, checks, donors, counts = result
        write_table(out / "replay_checks.csv", checks)
        write_table(out / "donors.csv", donors)
        write_table(out / "mean_retention.csv", retention(new, w))
        summarize(new, labels, p["subjects"], uids, out, "replay", w)
        info.update(
            replay="on",
            mean_source=a.mean_source,
            rounds=counts,
            aggregation="Average donors within each subject and UID before summarizing. No new mesh or embedding files.",
        )
    (out / "protocol.json").write_text(
        json.dumps(info, default=str, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[OK]", out)
    return out


if __name__ == "__main__":
    try:
        main(options())
    except (
        ImportError,
        KeyError,
        ValueError,
        RuntimeError,
        OSError,
        IndexError,
        BadZipFile,
        TypeError,
    ) as e:
        sys.exit(f"[PROFILE ERROR] {e}")
