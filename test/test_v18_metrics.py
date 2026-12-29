"""NumPy-only V18 regression tests with artificial keys and DINO tokens."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from roi18.metrics import score
from roi18.stats import _rank


class Metrics(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        labels = np.arange(9) % 2
        self.keys = [
            ("02691156", "02828884")[k] + f"/obj{i}" for i, k in enumerate(labels)
        ]
        self.y = np.random.default_rng(7).normal(size=(9, 16, 7)).astype(np.float16)
        residual = self.y[:, 5:].astype(np.float32)
        residual -= residual.mean(axis=1, keepdims=True)
        self.cd = np.mean((residual[:, None] - residual[None, :]) ** 2, axis=(-2, -1))
        self.cd[labels[:, None] != labels[None, :]] = np.inf
        self.run = dict(
            pred=self.y,
            logits=np.eye(2)[labels],
            stages=dict(
                vit_final=np.repeat(residual[:, None], 6, axis=1),
                query=residual.copy(),
            ),
            arms=dict(
                no_roi=np.repeat(self.y[:1], len(self.y), axis=0),
                negative=-self.y,
            ),
        )

    def read(self, name, **values):
        with (self.root / (name + ".csv")).open(encoding="utf-8-sig") as f:
            return [
                r
                for r in csv.DictReader(f)
                if all(r[k] == v for k, v in values.items())
            ]

    def test_legacy_and_diagnostics(self):
        result = score(
            self.root,
            ["x", "y"],
            self.keys,
            self.y,
            [self.run, self.run],
            True,
            self.cd,
            100,
            42,
        )
        json.dumps(result, allow_nan=False)
        for field in ("cls_cos", "cls_R1", "within_cls_R1", "within_res_R1", "top1"):
            self.assertAlmostEqual(result[field], 1.0)
        for field in ("glob_mse", "res_mse"):
            self.assertEqual(result[field], 0.0)
        for ref in ("GT_CD", "DINO"):
            rows = self.read("rsa", stage="vit_final", subject="MEAN", reference=ref)
            self.assertEqual(len(rows), 7)
            for row in rows:
                self.assertEqual(row["n_categories"], "2")
                for field in ("rho", "cross_subject_rho", "low95", "high95"):
                    self.assertAlmostEqual(float(row[field]), 1.0)
            (row,) = self.read(
                "rsa", stage="pred/no_roi", subject="MEAN", reference=ref
            )
            self.assertEqual(row["rho"], "")
            self.assertEqual(row["n_categories"], "0")
            (row,) = self.read(
                "rsa_changes",
                before="vit_final",
                after="query",
                subject="MEAN",
                reference=ref,
            )
            self.assertAlmostEqual(float(row["delta_rho"]), 0.0)
        (row,) = self.read("alignment", subject="MEAN", intervention="negative")
        self.assertAlmostEqual(float(row["direction_cos"]), -1.0)
        self.assertAlmostEqual(float(row["signed_projection"]), -1.0)
        (row,) = self.read("paired_gain", reference="negative", metric="direction_cos")
        self.assertAlmostEqual(float(row["gain"]), 2.0)
        (row,) = self.read("alignment", subject="MEAN", intervention="no_roi")
        self.assertEqual(row["direction_cos"], "")
        self.assertEqual(float(row["signed_projection"]), 0.0)

    def test_ties_fp16_and_score_only(self):
        keys = self.keys[::2]
        y = np.repeat(self.y[:1], len(keys), axis=0)
        pred = y.astype(np.float32)
        pred[:, :5] += 1.00003
        pred[:, 5:] -= 1.2
        run = dict(pred=pred, logits=np.ones((len(keys), 1)))
        result = score(self.root, ["x"], keys, y, [run])
        delta = pred[0].astype(np.float16).astype(np.float32) - y[0]
        mean = delta[5:].mean(0, keepdims=True)
        self.assertEqual(
            result["glob_mse"], np.mean(np.concatenate((delta[:5], mean)) ** 2)
        )
        self.assertEqual(result["res_mse"], np.mean((delta[5:] - mean) ** 2))
        for field in ("cls_R1", "within_cls_R1", "within_res_R1"):
            self.assertAlmostEqual(result[field], 1 / len(keys))
        self.assertFalse((self.root / "rsa.csv").exists())

    def test_singletons_and_midranks(self):
        np.testing.assert_allclose(
            _rank([1.0, 4.0, 4.0]), np.array([-2.0, 1.0, 1.0]) / np.sqrt(6)
        )
        y = self.y[:2]
        run = dict(pred=y, logits=np.eye(2))
        out = score(self.root, ["x"], self.keys[:2], y, [run], diagnostics=True)
        self.assertIsNone(out["within_res_R1"])
        (row,) = self.read("rsa", subject="MEAN")
        self.assertEqual(row["rho"], "")
        self.assertEqual(row["cross_subject_rho"], "")

    def test_reject_misaligned_runs(self):
        with self.assertRaises(ValueError):
            score(
                self.root, ["x"], self.keys, self.y, [dict(self.run, pred=self.y[:-1])]
            )
        with self.assertRaises(ValueError):
            score(self.root, ["x"], [self.keys[0]] * len(self.keys), self.y, [self.run])
        with self.assertRaises(ValueError):
            score(
                self.root,
                ["x", "y"],
                self.keys,
                self.y,
                [self.run, dict(self.run, arms={})],
                True,
            )


if __name__ == "__main__":
    unittest.main()
