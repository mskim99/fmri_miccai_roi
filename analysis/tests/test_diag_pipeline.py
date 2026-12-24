"""End-to-end report checks with synthetic exports, no torch or private data."""

import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from analysis.inputs import read_split
from analysis.uncertainty import paired_intervals
from analysis.paired import donors
from analysis.probe import score_centroids
from diagnose_prism import main
from preprocess import SYN
from train.g33_feat import TOKEN_SHAPE, split_keys
from train.run_io import DECODER_FORMAT, fingerprint, read_json, write_report


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class DiagnosticTests(unittest.TestCase):
    def test_donors(self):
        labels = np.array([1, 1, 2, 4, 4, 1, 4, 1])
        idx = donors(labels, 13)
        np.testing.assert_array_equal(np.sort(idx), np.arange(len(idx)))
        np.testing.assert_array_equal(idx, donors(labels, 13))
        np.testing.assert_array_equal(labels[idx], labels)
        self.assertEqual(np.flatnonzero(idx == np.arange(len(idx))).tolist(), [2])

    def test_exhaustive_donors(self):
        labels = np.repeat([4, 5, 6], [8, 4, 1])
        cycles = [donors(labels, 42, shift) for shift in range(1, 8)]
        for i, label in enumerate(labels):
            others = set(np.flatnonzero(labels == label)) - {i}
            self.assertEqual({c[i] for c in cycles[: len(others)]}, others)

    def test_paired_bootstrap(self):
        scores = []
        for sub in ("A", "B"):
            for i in range(4):
                row = dict(
                    subject=sub,
                    uid=str(i),
                    synset=str(i // 2),
                    within_res_R1=int(sub == "A"),
                    within_res_chance=0.5,
                )
                for field in ("glob", "res"):
                    for baseline in ("predicted", "oracle", "global"):
                        row[f"{baseline}_{field}_mse"] = 1
                    row[f"model_{field}_mse"] = float(sub == "A")
                scores.append(row)
        intervals = paired_intervals(scores, draws=100)
        for row in intervals:
            expected = 0.5 if row["metric"].startswith("gain") else 0.0
            self.assertEqual(row["lo95"], expected)
            self.assertEqual(row["hi95"], expected)
        with self.assertRaisesRegex(ValueError, "matched UID"):
            paired_intervals(scores[:-1])

    def test_probe_tie(self):
        self.assertAlmostEqual(
            score_centroids(np.ones((3, 2)), np.ones((13, 2)), [1, 3, 2]), 1 / 13
        )
        self.assertEqual(score_centroids(np.eye(3), np.eye(3), np.arange(3)), 1)

    def test_split(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ann = root / "annotations"
            ann.mkdir()
            ids = [f"uid{i}" for i in range(8)]
            train = [SYN[0] + "/" + u for u in ids]
            (ann / "core_train_list.txt").write_text("\n".join(train))
            (ann / "core_test_list.txt").write_text(SYN[0] + "/t1")
            fit, val = split_keys(train, 0.25)
            refs = [k for k in train if k.split("/")[1] in fit]
            bank = root / "roi_bank/manifest.json"
            meta = root / "v145a/manifest.json"
            subjects = ["one"]
            write_report(bank, dict(subjects=subjects, refs=refs, hold=0.25))
            write_report(
                meta, dict(subjects=subjects, variant="v145a", format=DECODER_FORMAT, hold=0.25)
            )
            args = SimpleNamespace(data=root), root, "v145a", subjects, None
            self.assertEqual(read_split(*args)[:2], (refs, val))
            write_report(bank, dict(subjects=subjects, refs=train, hold=0.25))
            with self.assertRaisesRegex(ValueError, "reference list"):
                read_split(*args)
            (ann / "core_test_list.txt").write_text(train[1])
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                read_split(*args)

    def test_full_report(self):
        with TemporaryDirectory() as tmp:
            self.run_report(Path(tmp))

    def run_report(self, root, n_class=2, n_per=2, mode="v145a"):
        sub = "sub-0001"
        fmt = DECODER_FORMAT
        cfg = root / "config.yaml"
        cfg.write_text(f"paths:\n  data: {root}\n")
        test_ids = [f"t{i}" for i in range(n_per * n_class)]
        train_ids = [f"r{i}" for i in range(len(SYN))]
        refs = [f"{s}/{u}" for s, u in zip(SYN, train_ids)]
        labels = np.arange(len(test_ids)) // n_per
        keys = [f"{SYN[j]}/{u}" for j, u in zip(labels, test_ids)]
        folder = root / sub / f"{mode}_step_4000" / "pred"
        ann, dino, gt = root / "annotations", root / "dino", root / "gt"
        for d in [folder / "tokens", ann, dino, gt]:
            d.mkdir(parents=True)
        for split, items in [("train", refs), ("test", keys)]:
            (ann / f"core_{split}_list.txt").write_text("\n".join(items))
        weights = root / mode / "decoder_4000.pt"
        weights.parent.mkdir()
        weights.write_bytes(b"test")
        x = np.zeros(TOKEN_SHAPE, dtype=np.float16)
        for i, u in enumerate(train_ids):
            x.fill(0)
            x[0, i] = 1
            x[5, i] = 1
            np.save(dino / f"{u}.npy", x)
        dino_hash = fingerprint([dino / f"{u}.npy" for u in sorted(train_ids)])
        gt_ids = np.array([train_ids.index(u) for u in sorted(train_ids)], dtype=np.int64)
        labels_digest = hashlib.sha256(gt_ids.tobytes()).hexdigest()
        write_report(root / "roi_bank/manifest.json", dict(subjects=[sub], refs=refs, hold=0))
        write_report(
            root / mode / "manifest.json",
            dict(
                variant=mode,
                format=fmt,
                subjects=[sub],
                hold=0,
                bank="bank",
                dino=dino_hash,
                labels_sha256=labels_digest,
            ),
        )
        token_hashes = {}
        raw = np.arange(len(test_ids) * 6 * 3, dtype=np.float32).reshape(-1, 6, 3)
        logits = np.eye(len(SYN), dtype=np.float32)[labels]
        for i, u in enumerate(test_ids):
            path = folder / "tokens" / f"{u}.npy"
            x.fill(0)
            x[0, i] = 1 + i / 10
            x[6 + i, i] = 1
            np.save(path, x)
            np.save(gt / f"{u}.npy", x)
            token_hashes[u] = fingerprint([path])
        m = dict(
            subject=sub,
            run=folder.parent.name,
            subject_index=0,
            uids=test_ids,
            step=4000,
            v4_mode=mode,
            bank="bank",
            queries=hashlib.sha256(raw).hexdigest(),
            decoder=fingerprint([weights]),
        )
        m["decoder_format"] = fmt
        write_report(folder / "manifest.json", m)
        fields = dict(logits=logits, classes=SYN)
        np.savez(folder / "analysis.npz", uids=test_ids, **fields)
        write_report(
            folder / "ready.json",
            dict(
                manifest=fingerprint([folder / "manifest.json"]),
                analysis=fingerprint([folder / "analysis.npz"]),
                tokens=token_hashes,
            ),
        )

        def batches(
            subject, uids, split="test", intervention="full", permutation=None, categories=None
        ):
            if split == "train":
                yield dict(roi_raw=np.ones((len(uids), 6, 3)), logits=np.eye(len(uids)))
                return
            for i, u in enumerate(uids):
                j = i if permutation is None else permutation[i]
                token = np.load(gt / f"{uids[j]}.npy")
                yield dict(roi_raw=raw[i : i + 1], logits=logits[j : j + 1], tokens=token[None])

        extractor = SimpleNamespace(
            iter_features=batches, refs=refs, classes=SYN, digest="bank", subjects=[sub]
        )
        base = [
            "--config",
            str(cfg),
            "--root",
            str(root),
            "--mode",
            mode,
            "--dino",
            str(dino),
            "--gt-dino",
            str(gt),
            "--subs",
            sub,
        ]
        extra = ["--task", "all", "--ablate", "--probe", "--save-features"]
        with patch("analysis.extract_roi.Extractor", return_value=extractor):
            out = main(base + extra)
        self.assertEqual(read_json(out / "protocol.json")["status"], "complete")
        self.assertEqual(len(rows(out / "category_per_uid.csv")), len(test_ids))
        summary = rows(out / "category_summary.csv")[-1]
        self.assertEqual(float(summary["gain_vs_oracle_res"]), 1)
        comparison = rows(out / "category_table.csv")
        self.assertEqual(len(comparison), 8)
        self.assertEqual(float(comparison[-1]["res_mse"]), 0)
        self.assertEqual(float(summary["within_res_R1"]), 1)
        self.assertAlmostEqual(float(summary["instance_cos"]), 1.0)
        self.assertEqual(int(summary["identified_uids"]), len(test_ids))
        by_arm = {
            r["intervention"]: r
            for r in rows(out / "intervention_summary.csv")
            if r["subject"] == "MEAN"
        }
        self.assertEqual(len(by_arm), 5)
        self.assertEqual(float(by_arm["full"]["cls_R1"]), 1)
        self.assertGreater(float(by_arm["swap_content"]["delta_res_mse"]), 0)
        self.assertEqual(float(by_arm["swap_profile"]["delta_within_cls_R1"]), -1)
        with np.load(out / f"{sub}_features.npz", allow_pickle=False) as npz:
            np.testing.assert_array_equal(npz["roi_raw"], raw)
        self.assertEqual(len(rows(out / "representation.csv")), 16)
        self.assertEqual(float(rows(out / "replay_check.csv")[0]["token_rmse"]), 0)
        with (folder / "tokens" / "t0.npy").open("ab") as f:
            f.write(b"x")
        with self.assertRaises(ValueError):
            main(base)
