"""Within-class donor assignment, checkpoint replay and paired effects."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from functools import lru_cache

import numpy as np

from analysis.category_baseline import errors, unit_residual
from analysis.inputs import retrieval
from preprocess import SYN
from train.run_io import (
    CLS_VARIANTS,
    DIRECT_VARIANTS,
    GROUP_VARIANTS,
    V146_VARIANTS,
    V147_VARIANTS,
    V148_VARIANTS,
    PATCH_VARIANTS,
)
from train.g33_feat import read_dino


def donors(labels, seed, offset=1):
    """Build one reproducible cycle per category, shared across subjects and arms."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    index = np.arange(len(labels))
    for label in np.unique(labels):
        group = rng.permutation(np.flatnonzero(labels == label))
        index[group] = np.roll(group, 1 + (offset - 1) % max(1, len(group) - 1))
    return index


def _patch_ranker(gt, uids, labels):
    """Compare to the same GT gallery for all interventions. Never cache predictions."""

    @lru_cache(maxsize=104)
    def reference(index):
        return unit_residual(read_dino(gt / f"{uids[index]}.npy"))

    def rank(index, token):
        choices = np.flatnonzero(labels == labels[index])
        if len(choices) < 2:
            return None
        query = unit_residual(token)
        if query is None:
            return None
        scores = []
        for j in choices:
            ref = reference(int(j))
            if ref is None:
                return None
            scores.append(np.einsum("i,i->", query, ref, dtype=np.float64))
        sims = np.clip(scores, -1, 1)
        winners = sims == sims.max()
        return float(winners[choices == index][0] / winners.sum())

    return rank


def replay(extractor, sub, keys, saved, gt, *, ablate, seed, all_detail_donors=False):
    """Keep only compact activations, scalar errors and a bounded GT cache across batches."""
    folder, saved_logits, manifest = saved
    labels = np.array([SYN.index(key.split("/")[0]) for key in keys])
    uids = [key.split("/")[1] for key in keys]
    _, inverse, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    opportunities = sizes[inverse.reshape(-1)] - 1
    features = {}
    rows = []
    checks = {}
    target_cls = np.stack([read_dino(gt / f"{uid}.npy")[0].copy() for uid in uids])
    arms = ["full"]
    mode = getattr(extractor, "mode", None)
    rank = (
        _patch_ranker(gt, uids, labels)
        if ablate and mode in (*V147_VARIANTS, *V148_VARIANTS, *DIRECT_VARIANTS)
        else None
    )
    if ablate:
        arms.extend(["content_only", "profile_only", "swap_content", "swap_profile"])
        if mode in (*V146_VARIANTS, *V147_VARIANTS, "v148ab"):
            arms.append("base_only")
        if mode == "v147ab":
            arms.append("no_instance")
        if mode in ("v147ab", "v148ab"):
            arms.append("swap_instance")
        if mode in DIRECT_VARIANTS:
            arms.append("swap_semantic")
        if mode in PATCH_VARIANTS:
            arms.extend(("swap_patches", "no_patch"))
        if mode == "v1410ab":
            arms.append("no_profile")
        if mode in GROUP_VARIANTS:
            arms.append("swap_detail")
    # A cycle at each nonzero offset reaches every other UID in the same class.
    # Shorter classes cycle too, but their repeated pairs are omitted below.
    rounds = [(arm, 1) for arm in arms]
    if all_detail_donors:
        if "swap_detail" not in arms:
            raise ValueError("Exhaustive detail swaps require a grouped model and --ablate")
        rounds.extend(("swap_detail", shift) for shift in range(2, int(sizes.max())))
    for arm, offset in rounds:
        perm = donors(labels, seed, offset)
        print(f"[TRACE] {sub} | {arm} | round {offset}", flush=True)
        swap = arm.startswith("swap_")
        fields = defaultdict(list)
        i = 0
        scores = []
        pred_cls = []
        replay_errors = []
        details_hash = hashlib.sha256()
        for batch in extractor.iter_features(
            sub, uids, intervention=arm, permutation=perm if swap else None, categories=labels
        ):
            tokens = batch["tokens"].astype(np.float16)
            if not np.isfinite(tokens).all():
                raise ValueError(f"Non-finite fp16 output at {sub} {arm}")
            if arm == "full":
                if "roi_detail" in batch:
                    details_hash.update(np.ascontiguousarray(batch["roi_detail"]))
                for name, x in batch.items():
                    if name != "tokens":
                        # Copy small views so that they cannot retain the entire token grid.
                        fields[name].append(x.copy())
            for token, logit in zip(tokens, batch["logits"]):
                uid = uids[i]
                pred_cls.append(token[0].copy())
                gt_token = read_dino(gt / f"{uid}.npy")
                original = read_dino(folder / "tokens" / f"{uid}.npy")
                glob, res = errors(token, gt_token)
                move_glob, move_res = errors(token, original)
                if arm == "full":
                    replay_errors.append(
                        np.mean(np.square(np.subtract(token, original, dtype=np.float32)))
                    )
                toward = None
                if (
                    arm in ("swap_detail", "swap_instance", "swap_semantic", "swap_patches")
                    and offset <= opportunities[i]
                ):
                    donor_target = read_dino(gt / f"{uids[perm[i]]}.npy")
                    toward = errors(original, donor_target)[1] - errors(token, donor_target)[1]
                scores.append(
                    dict(
                        subject=sub,
                        intervention=arm,
                        uid=uid,
                        synset=SYN[labels[i]],
                        donor_uid=uids[perm[i]] if swap and perm[i] != i else None,
                        semantic_top1=float(np.argmax(logit) == labels[i]),
                        glob_mse=glob,
                        res_mse=res,
                        shift_glob_mse=move_glob,
                        shift_res_mse=move_res,
                        toward_donor_res=toward,
                    )
                )
                if rank is not None:
                    scores[-1]["within_res_R1"] = rank(i, token)
                i += 1
        if i != len(uids):
            raise ValueError(f"Incomplete trace at {sub} {arm}")
        if arm == "full":
            features = {name: np.concatenate(arrays) for name, arrays in fields.items()}
            if (
                hashlib.sha256(np.ascontiguousarray(features["roi_raw"])).hexdigest()
                != manifest["queries"]
            ):
                raise ValueError(f"Current G33 queries differ from saved prediction for {sub}")
            if mode in PATCH_VARIANTS and extractor.patch_digest != manifest.get("roi_patches"):
                raise ValueError(f"Current ROI patch tokens differ from saved prediction for {sub}")
            if mode in CLS_VARIANTS and (
                "roi_cls" not in features
                or hashlib.sha256(np.ascontiguousarray(features["roi_cls"])).hexdigest()
                != manifest.get("roi_cls")
            ):
                raise ValueError(f"Current ROI CLS differs from saved prediction for {sub}")
            if "roi_detail" in features and details_hash.hexdigest() != manifest.get(
                "detail_features"
            ):
                raise ValueError(f"Current intra-ROI features differ from prediction for {sub}")
            checks = dict(
                subject=sub,
                token_rmse=float(np.sqrt(np.mean(replay_errors))),
                logit_rmse=float(np.sqrt(np.mean(np.square(features["logits"] - saved_logits)))),
                top1_disagreements=int(
                    np.sum(features["logits"].argmax(1) != saved_logits.argmax(1))
                ),
            )
            if mode in PATCH_VARIANTS:
                from analysis.representation import patch_diagnostics

                checks.update(patch_diagnostics(features, frozen=mode == "v1411ab"))
            print(
                f"[REPLAY] {sub} token RMSE={checks['token_rmse']:.6g}, "
                f"logit RMSE={checks['logit_rmse']:.6g} | top-1 disagreements={checks['top1_disagreements']}",
                flush=True,
            )
            # Device and batch size can change rounding. Do not mix materially different runs.
            if checks["token_rmse"] > 0.01 or checks["logit_rmse"] > 0.001:
                raise ValueError(
                    f"Replay differs from export at {sub}. Check the original device and --batch-size."
                )
        cos, hit, within = retrieval(pred_cls, target_cls, labels)
        if arm == "full":
            full = scores
        for j, row in enumerate(scores):
            if arm == "swap_detail" and offset > opportunities[j]:
                continue
            row.update(
                cls_cos=float(cos[j]),
                cls_R1=float(hit[j]),
                within_cls_R1=None if np.isnan(within[j]) else float(within[j]),
            )
            for field in (
                "semantic_top1",
                "glob_mse",
                "res_mse",
                "cls_cos",
                "cls_R1",
                "within_cls_R1",
                *(("within_res_R1",) if rank is not None else ()),
            ):
                ref = full[j][field]
                row["delta_" + field] = (
                    None if row[field] is None or ref is None else row[field] - ref
                )
            rows.append(row)
    return features, rows, checks


def summarize_replays(rows):
    """A singleton class does not provide any valid swap donor."""
    groups = defaultdict(list)
    for row in rows:
        if row["intervention"].startswith("swap_") and row["donor_uid"] is None:
            continue
        for sub in (row["subject"], "MEAN"):
            groups[sub, row["intervention"]].append(row)
    result = []
    for (sub, arm), items in groups.items():
        summary = dict(subject=sub, intervention=arm, n=len(items))
        for key in items[0]:
            if key in ("subject", "intervention", "uid", "synset", "donor_uid"):
                continue
            valid = [row[key] for row in items if row[key] is not None]
            summary[key] = float(np.mean(valid)) if valid else None
        result.append(summary)
    return result


def layer_means(rows):
    """Subject-wise descriptive averages. Retain blank cells for undefined metrics."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["layer"], row["roi"]].append(row)
    summary = []
    for (layer, roi), items in groups.items():
        result = dict(subject="MEAN", layer=layer, roi=roi)
        for k in items[0]:
            if k in result:
                continue
            values = [row[k] for row in items if row[k] is not None]
            result[k] = float(np.mean(values)) if values else None
        summary.append(result)
    return summary
