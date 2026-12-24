"""Run with python -m unittest discover -s analysis/tests -p 'test_diag_representation.py'."""

import json
import unittest

import numpy as np

from analysis.representation import describe_layers, dino_reference


class TestRepresentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labels = np.repeat(["A", "B", "C"], [3, 3, 2])
        cls.signal = np.array([1, 2, 5, 10, 11, 13, 16, 20], dtype=float)

        def tokens():
            # A reusable buffer checks that per-UID descriptors own their data.
            buf = np.zeros((1374, 1024), dtype=np.float32)
            for i, value in enumerate(cls.signal):
                buf[0, 0] = value
                buf[1:5] = i % 2
                buf[5:, 0] = i % 3
                buf[5, 0] += value**2
                yield buf

        cls.gt = dino_reference(tokens(), patch_grid=2)

    def rows(self, **features):
        return describe_layers(features, self.labels, self.gt, ("V1", "V2"), subject="sub-test")

    def test_references_exclude_registers_and_patch_mean(self):
        x = self.signal
        np.testing.assert_allclose(self.gt["cls"], np.abs(x[:, None] - x))
        # The first patch is in one 19x19 cell. Global bias cancels in all four.
        gain = np.linalg.norm(np.array([1 / 19**2, 0, 0, 0]) - 1 / 37**2)
        np.testing.assert_allclose(
            self.gt["patch"], np.abs(x[:, None] ** 2 - x**2) * gain, atol=1e-12
        )

    def test_geometry_and_finite_sample_baseline(self):
        x = self.signal
        (row,) = self.rows(semantic_features=np.stack([x, -x + 100], axis=1))
        self.assertEqual(
            (row["subject"], row["layer"], row["roi"]), ("sub-test", "semantic_features", "ALL")
        )
        self.assertAlmostEqual(row["rsa_cls"], 1)
        self.assertAlmostEqual(row["rsa_cls_within"], 1)
        self.assertEqual(row["rsa_cls_groups"], 2)  # C has just one pair
        self.assertAlmostEqual(row["centered_rms"], x.std())
        self.assertAlmostEqual(row["between_frac_null"], 2 / 7)
        expected = sum(z.size * z.var() for z in np.split(x, [3, 6])) / (x.size * x.var())
        self.assertAlmostEqual(row["within_frac"], expected)
        self.assertAlmostEqual(row["between_frac"], 1 - expected)
        self.assertIsNone(row["bank_entropy"])
        (row,) = self.rows(patch_features=(x**2)[:, None, None])
        self.assertAlmostEqual(row["rsa_patch_within"], 1)

    def test_post_head(self):
        cls = np.zeros((8, 1024), dtype=np.float32)
        patch = np.zeros((8, 4, 1024), dtype=np.float32)
        cls[:, 0] = self.signal
        patch[:, 0, 0] = self.signal**2
        patch[:, 1, 0] = -(self.signal**2)
        a, b = self.rows(dino_cls=cls, dino_patch=patch)
        self.assertEqual((a["layer"], b["layer"]), ("dino_cls", "dino_patch"))
        self.assertEqual((a["dim"], b["dim"]), (1024, 4096))
        self.assertAlmostEqual(a["rsa_cls_within"], 1)
        self.assertAlmostEqual(b["rsa_patch_within"], 1)

    def test_no_false_within_score_for_category_only_or_collapsed_layers(self):
        encoded = np.eye(3)[np.repeat([0, 1, 2], [3, 3, 2])]
        rows = self.rows(roi_memory=np.stack([encoded, np.zeros_like(encoded)], axis=1))
        self.assertEqual([r["roi"] for r in rows], ["ALL", "V1", "V2"])
        self.assertEqual(rows[0]["dim"], 6)
        self.assertEqual(rows[1]["cos_same"], 1)
        self.assertEqual(rows[1]["cos_other"], 0)
        self.assertEqual(rows[1]["between_frac"], 1)
        self.assertIsNone(rows[1]["rsa_cls_within"])
        self.assertEqual(rows[1]["rsa_cls_groups"], 0)
        for name in ("cos_same", "between_frac", "within_frac", "rsa_patch", "rsa_patch_within"):
            self.assertIsNone(rows[2][name])
        json.dumps(rows, allow_nan=False)

    def test_bank_stats_do_not_combine_probability_spaces(self):
        weights = np.tile([[0, 0.5, 0.5], [1, 0, 0]], (8, 1, 1))
        pooled, uniform, one, semantic = self.rows(roi_weights=weights, logits=np.ones((8, 3)))
        self.assertEqual(tuple(pooled), tuple(semantic))
        self.assertAlmostEqual(uniform["bank_entropy"], np.log(2))
        self.assertEqual(uniform["bank_nonzero"], 2)
        self.assertEqual(one["bank_max"], 1)
        self.assertEqual(one["bank_eff_k"], 1)
        self.assertEqual(pooled["bank_eff_k"], 1.5)
        self.assertAlmostEqual(pooled["bank_entropy"], np.log(2) / 2)
        self.assertIsNone(semantic["bank_max"])

    def test_invalid_data(self):
        for bad in (
            {"roi_weights": np.ones((8, 2, 3))},
            {"roi_profiles": np.zeros((8, 1, 3))},
            {"semantic_features": np.zeros((7, 2))},
            {"global_features": np.full((8, 6, 2), np.nan)},
            {"tokens": np.ones((8, 2, 3))},
        ):
            with self.subTest(key=next(iter(bad))), self.assertRaises(ValueError):
                self.rows(**bad)
        with self.assertRaises(ValueError):
            dino_reference([np.ones((1, 1024))])


if __name__ == "__main__":
    unittest.main()
