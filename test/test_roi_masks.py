"""Synthetic tests for subject-specific offline soft ROI mask fitting."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from train.roi_masks import (
    ROI_NAMES,
    build_subject,
    fit_mask,
    load_masks,
    main,
    patch_mean,
)


class MaskTests(unittest.TestCase):
    def test_patch_order(self):
        grid = np.arange(256).reshape(1, 16, 16)
        pixel = grid.repeat(16, axis=1).repeat(16, axis=2)
        np.testing.assert_array_equal(patch_mean(pixel), grid.reshape(1, 256))

    def test_formula_and_exact_support(self):
        x = np.zeros((6, 256))
        x[:, :7] = np.random.default_rng(234).normal(size=(6, 7))
        a = np.eye(6, 256)
        a[0, 6], a[1, 6] = 0.75, 0.25
        bg = np.full(256, 0.3)
        m, c = fit_mask(x, a, bg, tau=0.5, background_logit=0.2)
        b = (x @ a.T) / a.sum(1)
        expected_corr = np.corrcoef(b.T, x[:, :7].T)[:6, 6:]
        expected = a[:, :7] * np.exp(expected_corr / 0.5)
        expected /= expected.sum(0) + 0.3 * np.exp(0.2 / 0.5)
        np.testing.assert_allclose(c[:, :7], expected_corr, atol=1e-6)
        np.testing.assert_allclose(m[:, :7], expected, atol=1e-6)
        self.assertTrue((m[:, 7:] == 0).all())
        self.assertTrue((m[a == 0] == 0).all())
        self.assertTrue((m.sum(0) <= 1).all())

    def test_invalid_priors_or_data(self):
        x = np.arange(10 * 256, dtype=float).reshape(10, -1)
        a = np.eye(6, 256)
        with self.assertRaisesRegex(ValueError, "no support"):
            fit_mask(x, a * 0)
        with self.assertRaisesRegex(ValueError, "Constant"):
            fit_mask(x * 0, a)
        with self.assertRaisesRegex(ValueError, "background support"):
            fit_mask(x, a, np.zeros(256))
        with self.assertRaisesRegex(ValueError, "positive"):
            fit_mask(x, a, tau=0)
        with self.assertRaisesRegex(ValueError, "finite"):
            fit_mask(x * np.nan, a)

    def test_training_frames_only_and_cache_validation(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            sub = "sub-0001"
            atlas, out = data / "atlas", data / "masks"
            annot, samples = data / "annotations", data / sub / "npy_data" / "03001627"
            for d in [annot, samples, atlas]:
                d.mkdir(parents=True)
            keys = ["03001627/first", "03001627/missing"]
            (annot / "core_train_list.txt").write_text("\n".join(keys))
            (annot / "core_test_list.txt").write_text("03001627/test")
            # Reading test fMRI or frame indices 0,1,8 would fail this test.
            np.save(samples / "test.npy", np.ones(2))
            frames = np.random.default_rng(234).normal(size=(9, 256, 256)).astype(np.float32)
            frames[[0, 1, 8]] = np.nan
            np.save(samples / "first.npy", frames)
            grid = np.eye(6, 256).reshape(6, 16, 16)
            prior = grid.repeat(16, axis=1).repeat(16, axis=2)
            path = atlas / f"{sub}.npz"
            np.savez(path, atlas=prior, subject=sub, roi_names=ROI_NAMES)
            main(
                [
                    "--data",
                    tmp,
                    "--atlas-dir",
                    str(atlas),
                    "--out",
                    str(out),
                    "--subjects",
                    sub,
                    "--tau",
                    "0.75",
                ]
            )
            mask = load_masks(out, [sub], keys)
            with self.assertRaisesRegex(ValueError, "available training scans changed"):
                load_masks(out, [sub], keys, available_keys={sub: keys})
            self.assertEqual(mask.shape, (1, 6, 256))
            self.assertEqual(mask.dtype, np.float32)
            expected = 1.0 / (1.0 + np.exp(-1 / 0.75))
            np.testing.assert_allclose(mask[0], np.eye(6, 256) * expected, atol=1e-6)
            with np.load(out / f"{sub}.npz", allow_pickle=False) as z:
                self.assertEqual(z["used_keys"].tolist(), keys[:1])
                self.assertEqual(z["frames"].tolist(), list(range(2, 8)))
            with self.assertRaisesRegex(ValueError, "order changed"):
                load_masks(out, [sub], keys[::-1])
            (annot / "core_test_list.txt").write_text(keys[0])
            with self.assertRaisesRegex(ValueError, "overlap"):
                build_subject(data, atlas, out, sub)
            np.savez(path, atlas=prior, roi_names=ROI_NAMES[::-1])
            with self.assertRaisesRegex(ValueError, "ROI order"):
                build_subject(data, atlas, out, sub)
            np.savez(path, atlas=prior, subject="sub-0006")
            with self.assertRaisesRegex(ValueError, "Subject metadata"):
                build_subject(data, atlas, out, sub)


if __name__ == "__main__":
    unittest.main()
