"""Numerical and split-integrity tests for the CPU category diagnostics."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from analysis.category_baseline import (
    build_means,
    decompose,
    errors,
    evaluate_category,
    summarize_category,
)
from preprocess import SYN

A, B, C = SYN[:3]


def tokens(level, detail):
    x = np.full((7, 2), level, dtype=np.float16)
    x[5] += detail
    x[6] -= detail
    return x


def logits(*categories):
    return np.eye(len(SYN))[[SYN.index(c) for c in categories]]


class CategoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # Exercise the project's strict read_dino using a small test-only grid.
        shape = patch("train.g33_feat.TOKEN_SHAPE", (7, 2))
        shape.start()
        self.addCleanup(shape.stop)
        self.train, self.pred, self.gt = [Path(tmp.name) / d for d in ("train", "pred", "gt")]
        for folder in (self.train, self.pred, self.gt):
            folder.mkdir()
        self.keys = [f"{A}/a", f"{B}/b", f"{A}/c"]
        np.save(self.train / "a", tokens(1, 2))
        np.save(self.train / "b", tokens(6, -1))
        np.save(self.train / "c", tokens(3, -2))
        self.means = build_means(self.keys, self.train, {"val", "test"})

    def pair(self, uid, pred, gt):
        np.save(self.pred / uid, pred)
        np.save(self.gt / uid, gt)

    def evaluate(self, keys, scores=None, **kwargs):
        return evaluate_category(self.means, keys, self.pred, self.gt, scores, **kwargs)

    def test_class_and_global_means_use_objects_as_samples(self):
        self.assertEqual(self.means.counts, {A: 2, B: 1})
        self.assertEqual(self.means.fit_uids, {"a", "b", "c"})
        np.testing.assert_array_equal(self.means.by_category[A], tokens(2, 0))
        np.testing.assert_array_equal(self.means.by_category[B], tokens(6, -1))
        expected = (2 * tokens(2, 0).astype(np.float32) + tokens(6, -1)) / 3
        np.testing.assert_allclose(self.means.global_mean, expected)

    def test_global_slots_include_patch_mean_and_residual_is_centered(self):
        x = tokens(2, 3)
        x[:5] = 1
        original = x.copy()
        glob, res = decompose(x)
        self.assertEqual(glob.shape, (6, 2))
        self.assertEqual(glob.dtype, np.float32)
        np.testing.assert_array_equal(glob[-1], [2, 2])
        np.testing.assert_array_equal(res, [[3, 3], [-3, -3]])
        np.testing.assert_array_equal(x, original)
        self.assertEqual(errors(x, tokens(0, 0)), (1.5, 9))
        with self.assertRaises(ValueError):
            errors(x, x[:1])

    def test_baselines_semantic_mistakes_and_ratio_of_means(self):
        self.pair("x", tokens(3, 1), tokens(3, 1))
        self.pair("y", tokens(3, 1), tokens(5, 3))
        rows = self.evaluate([f"{A}/x", f"{A}/y"], logits(A, B))
        x, y = rows
        self.assertEqual((x["pred_synset"], y["pred_synset"]), (A, B))
        self.assertEqual((x["predicted_res_mse"], y["predicted_res_mse"]), (1, 16))
        self.assertEqual((x["oracle_res_mse"], y["oracle_res_mse"]), (1, 9))
        self.assertAlmostEqual(y["gain_vs_oracle_glob"], 1 - 4 / 9)
        summary = summarize_category(rows)
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["semantic_top1"], 0.5)
        self.assertEqual(summary["model_res_mse"], 2)
        self.assertAlmostEqual(summary["gain_vs_oracle_res"], 1 - 4 / 10)
        self.assertAlmostEqual(summary["gain_vs_predicted_res"], 1 - 4 / 17)
        self.assertEqual(y["model_to_predicted_glob_mse"], 9)
        self.assertEqual(y["model_to_predicted_res_mse"], 4)
        self.assertAlmostEqual(summary["deviation_ratio_oracle_res"], 2 / 10)
        self.assertAlmostEqual(summary["deviation_ratio_predicted_res"], 5 / 17)
        json.dumps([rows, summary], allow_nan=False)

    def test_template_collapse_and_reversed_object_detail(self):
        # Equal distance from the template does not imply matching the object.
        self.pair("x", tokens(2, 0), tokens(3, 1))
        self.pair("y", tokens(6, -1), tokens(3, 1))
        self.pair("z", tokens(1, -1), tokens(3, 1))
        x, y, z = self.evaluate([f"{A}/x", f"{A}/y", f"{A}/z"], logits(A, B, A), retrieval=False)
        self.assertEqual(x["gain_vs_oracle_res"], 0)
        self.assertEqual(x["deviation_ratio_oracle_res"], 0)
        self.assertEqual(y["deviation_ratio_predicted_glob"], 0)
        self.assertEqual(y["deviation_ratio_oracle_glob"], 16)
        self.assertEqual(z["deviation_ratio_oracle_res"], 1)
        self.assertEqual(z["gain_vs_oracle_res"], -3)

    def test_within_category_only_and_preserves_annotation_order(self):
        self.pair("x", tokens(31, 3), tokens(2, 1))
        self.pair("z", tokens(31, 3), tokens(2, 1))
        self.pair("y", tokens(31, 3), tokens(2, -1))
        rows = self.evaluate([f"{A}/x", f"{B}/z", f"{A}/y"])
        self.assertEqual([r["uid"] for r in rows], ["x", "z", "y"])
        self.assertEqual([r["within_res_R1"] for r in rows], [1, None, 0])
        self.assertAlmostEqual(rows[0]["within_res_margin"], 2)
        self.assertAlmostEqual(rows[2]["within_res_margin"], -2)
        summary = summarize_category(rows)
        self.assertEqual(summary["within_res_n"], 2)
        self.assertEqual(summary["within_res_chance"], 0.5)
        self.assertEqual(summary["within_res_R1"], 0.5)
        self.assertIsNone(summary["semantic_top1"])
        self.assertIsNone(summary["gain_vs_predicted_glob"])
        self.assertIsNone(summary["model_to_predicted_res_mse"])
        self.assertIsNone(summary["deviation_ratio_predicted_glob"])

    def test_ties_across_blocks_and_disabled_retrieval(self):
        names = [f"query{i}" for i in range(9)]
        for name in names:
            self.pair(name, tokens(1, 1), tokens(2, 1))
        keys = [f"{A}/{name}" for name in names]
        for row in self.evaluate(keys):
            self.assertEqual(row["within_res_R1"], 1 / 9)
            self.assertEqual(row["within_res_margin"], 0)
        self.assertEqual(
            summarize_category(self.evaluate(keys, retrieval=False))["within_res_n"], 0
        )

    def test_degenerate_mse_and_zero_vectors(self):
        self.pair("x", tokens(1, 1), tokens(2, 0))
        self.pair("y", tokens(1, 0), tokens(2, 1))
        keys = [f"{A}/x", f"{A}/y"]
        rows = self.evaluate(keys, logits(A, A))
        self.assertIsNone(rows[0]["gain_vs_oracle_res"])
        summary = summarize_category(rows)
        self.assertIsNone(summary["gain_vs_oracle_glob"])
        self.assertIsNone(summary["deviation_ratio_oracle_glob"])
        self.assertEqual(summary["within_res_n"], 0)
        self.assertIsNone(summary["within_res_R1"])
        json.dumps(summary, allow_nan=False)
        np.save(self.gt / "x", tokens(2, -1))
        self.assertEqual(summarize_category(self.evaluate(keys))["within_res_n"], 1)

    def test_missing_class_or_invalid_logits_are_never_replaced(self):
        with self.assertRaisesRegex(ValueError, "Missing training template"):
            self.evaluate([f"{C}/test"])
        with self.assertRaisesRegex(ValueError, "Missing training template"):
            self.evaluate([f"{A}/test"], logits(C))
        for bad in (logits(A, A), np.zeros((1, 2)), logits(A) * np.nan):
            with self.assertRaisesRegex(ValueError, "logits"):
                self.evaluate([f"{A}/test"], bad)

    def test_uid_protection_precedes_file_access(self):
        for exclusions in ("test", [f"{A}/test"]):
            with self.assertRaisesRegex(ValueError, "bare UIDs"):
                build_means(self.keys, self.train, exclusions)
        for bad in ("test", "val"):
            with self.assertRaisesRegex(ValueError, "Held-out or test UID"):
                build_means([f"{A}/unavailable", f"{B}/{bad}"], self.train, {"test", "val"})
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self.evaluate([f"{B}/a"])
        for keys in ([], [f"{A}/x", f"{B}/x"], [f"{A}/.."], ["unknown/x"]):
            with self.assertRaises(ValueError):
                build_means(keys, self.train, {"test"})
            with self.assertRaises(ValueError):
                self.evaluate(keys)

    def test_strict_dino_validation_and_identity_check(self):
        self.pair("test", tokens(1, 0), tokens(1, 1))
        for bad in (tokens(1, 1)[:6], tokens(1, 1).astype(np.float32), tokens(1, 1) * np.nan):
            np.save(self.train / "a", bad)
            with self.assertRaisesRegex(ValueError, "finite float16"):
                build_means(self.keys, self.train, {"test"})
            np.save(self.pred / "test", bad)
            with self.assertRaisesRegex(ValueError, "finite float16"):
                self.evaluate([f"{A}/test"])
        with self.assertRaisesRegex(ValueError, "same file"):
            evaluate_category(self.means, [f"{A}/test"], self.gt, self.gt, None)
