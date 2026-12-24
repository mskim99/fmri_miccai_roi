"""CPU-only V15 target checks. No pretrained weights, downloads or fMRI data."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless

import numpy as np
import torch

from preprocess import SYN
from train.g33_feat import TOKEN_SHAPE
from train.v15_targets import Targets, _appearance, validate_targets


class TestV15Targets(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.args = SimpleNamespace(
            targets=root,
            dino=root / "dino",
            app_tgt=root / "app_target.npz",
            out=root / "variant",
            prototypes=None,
            clip_model="unit",
            clip_pretrained="none",
            resume=False,
            cache_dino=False,
        )
        self.refs = [SYN[1] + "/a", SYN[0] + "/b"]
        self.args.dino.mkdir()
        for i, uid in enumerate(("a", "b")):
            np.save(self.args.dino / f"{uid}.npy", np.full(TOKEN_SHAPE, i, dtype=np.float16))
        np.savez(self.args.app_tgt, keys=["b", "a"], app=[[3, 4], [1, 2]], ok=[True, True])
        torch.save(dict(classes=SYN, text=torch.eye(13, 1024)), root / "clip_prototypes.pt")

    def test_preflight_no_writes_ordered_batches_and_resume(self):
        a = self.args
        before = [p.stat().st_mtime_ns for p in sorted(a.dino.iterdir())]
        validate_targets(a, self.refs, [])
        self.assertFalse(a.out.exists())
        data = Targets(a, self.refs, [])
        pairs = [(1, 1), (0, 0), (1, 1)]
        batch = data.batch(pairs)
        self.assertEqual(batch["app"].tolist(), [[3.0, 4.0], [1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(batch["cls"].tolist(), [0, 1, 0])
        self.assertEqual(batch["cond_tokens"][:, 0, 0].tolist(), [1, 0, 1])
        (a.targets / "clip_prototypes.pt").unlink()
        a.resume = a.cache_dino = True
        loaded = Targets(a, self.refs, [])
        self.assertEqual(loaded.identity, data.identity)
        self.assertTrue(torch.equal(loaded.batch(pairs)["cond_tokens"], batch["cond_tokens"]))
        self.assertEqual(before, [p.stat().st_mtime_ns for p in sorted(a.dino.iterdir())])

    def test_clip_and_dino_validation(self):
        a = self.args
        torch.save(
            dict(classes=SYN[::-1], text=torch.eye(13, 1024)), a.targets / "clip_prototypes.pt"
        )
        with self.assertRaisesRegex(ValueError, "Invalid CLIP"):
            validate_targets(a, self.refs, [])
        np.save(a.dino / "a.npy", np.ones((2, 2)))
        with self.assertRaisesRegex(ValueError, "DINO"):
            validate_targets(a, self.refs, [])
        (a.dino / "a.npy").unlink()
        with self.assertRaises(FileNotFoundError):
            validate_targets(a, self.refs, [])
        self.assertFalse((a.dino / "a.npy").exists())

    def test_appearance_pca_fitted_only_on_refs(self):
        a = self.args
        keys = [f"{SYN[0]}/uid{i}" for i in range(8)]
        rng = np.random.default_rng(2)
        texture = rng.normal(size=(8, 12))
        high = rng.normal(size=8)

        def fit():
            np.savez(a.targets / "texture.npz", keys=keys, tex_ob=texture, band_hi=high)
            return _appearance(a, keys[:-1], keys[-1:])[0]

        first = fit()
        texture[-1] *= 1000
        second = fit()
        self.assertTrue(torch.equal(first[:-1], second[:-1]))
        self.assertFalse(torch.equal(first[-1], second[-1]))
        self.assertTrue(torch.allclose(first[:-1].mean(0), torch.zeros(2), atol=1e-6))

    @skipUnless(importlib.util.find_spec("cv2"), "OpenCV is needed only for frame fallback")
    def test_frame_fallback(self):
        import cv2

        a = self.args
        a.app_tgt.unlink()
        rng = np.random.default_rng(3)
        keys = [f"{SYN[0]}/u{i}" for i in range(6)]
        for i in range(len(keys)):
            root = a.targets / "frames" / f"u{i}"
            root.mkdir(parents=True)
            image = rng.integers(0, 255, size=(80, 80, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(root / "0.png"), image))
        app, ok = _appearance(a, keys, [])
        self.assertEqual(tuple(app.shape), (6, 2))
        self.assertTrue(ok.all())
