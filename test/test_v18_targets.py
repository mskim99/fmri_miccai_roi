"""Offline V18 target contracts. No network, personal data or pretrained files."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from roi18 import targets


class Targets(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.train = ["02691156/z", "02691156/a", "03001627/b"]
        self.test = ["02691156/q", "02691156/y"]
        self.args = SimpleNamespace(
            dino=self.root / "train",
            gt_dino=self.root / "held",
            gt_mesh=self.root / "meshes",
            cache_dir=self.root / "cache",
            data_root=self.root,
            samples=48,
            seed=42,
            teacher="dino",
            test_cd=False,
        )
        ann = self.root / "annotations"
        ann.mkdir()
        for split, keys, folder in (
            ("train", self.train, self.args.dino),
            ("test", self.test, self.args.gt_dino),
        ):
            (ann / f"core_{split}_list.txt").write_text(
                "\n".join(keys), encoding="ascii"
            )
            folder.mkdir()
            for i, key in enumerate(keys):
                np.save(
                    folder / f"{key.split('/')[1]}.npy",
                    np.full(targets.TOKEN_SHAPE, i, np.float16),
                )

    def test_dino_preflight_and_digest(self):
        a = self.args
        with patch.dict(
            "sys.modules", {"trimesh": None, "evaluate": None, "scipy": None}
        ):
            targets.validate(a, self.train)
            targets.validate(a, self.test, test=True)
            x, h = targets.load_dino(a.dino, self.train)
            self.assertEqual(x.dtype, torch.float16)
            self.assertEqual(x[:, 0, 0].tolist(), [0, 1, 2])
            self.assertEqual(len(h), 64)
            self.assertEqual(h, targets.load_dino(a.dino, self.train)[1])
            self.assertNotEqual(h, targets.load_dino(a.dino, self.train[::-1])[1])
        self.assertFalse(a.cache_dir.exists())
        with self.assertRaisesRegex(ValueError, "UID"):
            targets.validate(a, self.test)
        with self.assertRaisesRegex(ValueError, "UID"):
            targets.validate(a, self.train[:1], test=True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            targets.load_dino(a.dino, self.train * 2)
        with self.assertRaises(ValueError):
            targets.load_dino(a.dino, ["02691156/../z"])
        np.save(a.dino / "a.npy", np.full(targets.TOKEN_SHAPE, np.inf, np.float16))
        with self.assertRaisesRegex(ValueError, "finite"):
            targets.validate(a, self.train)
        targets.validate(a, self.test, test=True)

    def test_val_fold_from_train_only(self):
        a = self.args
        a.split = "val"
        a.gt_dino = a.dino
        targets.validate(a, self.train[:1], test=True)
        with self.assertRaisesRegex(ValueError, "UID"):
            targets.validate(a, self.test, test=True)
        (self.root / "annotations/core_test_list.txt").unlink()
        targets.validate(a, self.train[1:])
        targets.validate(a, self.train[:1], test=True)

    def test_prefix_projection_and_lookup_independence(self):
        x, _ = targets.load_dino(self.args.dino, self.train)
        labels = torch.tensor([0, 0, 1])
        x[:, :5] = 89
        out = targets.values(x, labels, "cpu")
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(tuple(out.shape), (3, 16, 128))
        self.assertEqual(out[0].abs().max().item(), 0.0)
        self.assertTrue(out[1].abs().max().item() > 0)
        self.assertTrue(torch.equal(out[1] * 2, out[2]))
        x[0] = 3
        x[:, :5] = -10
        self.assertTrue(torch.equal(out[1:], targets.values(x, labels, "cpu")[1:]))
        self.assertTrue(torch.equal(out[1:], targets.values(x[1:], labels[1:], "cpu")))
        matrix = targets._projection()
        torch.testing.assert_close(matrix.T @ matrix, torch.eye(128))

    def test_patch_mse(self):
        generator = torch.Generator().manual_seed(42)
        x = torch.randn(4, *targets.TOKEN_SHAPE, generator=generator).half()
        x[2] = -x[0]
        labels = torch.tensor([0, 0, 0, 1])
        distances = targets.dino_geometry(x, labels)
        self.assertTrue(torch.equal(distances, distances.T))
        self.assertTrue(torch.isinf(distances[-1, :-1]).all())
        self.assertEqual(distances.diagonal().sum().item(), 0)
        p = x[:3, 5:].float()
        p = (p - p.mean(1, keepdim=True)).flatten(1)
        expected = (p[:, None] - p[None, :]).square().mean(-1)
        torch.testing.assert_close(distances[:3, :3], expected, atol=2e-5, rtol=2e-5)
        x[:, :5] = 0
        self.assertTrue(torch.equal(distances, targets.dino_geometry(x, labels)))

    @unittest.skipUnless(
        all(importlib.util.find_spec(k) for k in ("scipy", "trimesh")),
        "Optional geometry dependencies unavailable",
    )
    def test_split_geometry_and_cache(self):
        from roi18 import mesh_io

        a = self.args
        self.assertEqual(set(targets.dependencies()), {"numpy", "scipy", "trimesh"})
        a.teacher = "cd"
        a.gt_mesh.mkdir()
        with ZipFile(a.gt_mesh / "03001627.zip", "w") as archive:
            for i, key in enumerate(self.train + self.test):
                entry = f"{key}/models/model_normalized.obj"
                data = f"v 0 0 0\nv {i + 1} 0 0\nv 0 1 0\nf 1 2 3\n"
                if key.startswith("03001627"):
                    archive.writestr(entry, data)
                else:
                    dst = a.gt_mesh / entry
                    dst.parent.mkdir(parents=True)
                    dst.write_text(data, encoding="ascii")
        targets.validate(a, self.train)
        self.assertFalse(a.cache_dir.exists())
        source = a.gt_mesh / self.train[0] / "models/model_normalized.obj"
        # Simulate older versions with no seeded sampling API.
        with patch(
            "trimesh.sample.sample_surface",
            side_effect=AssertionError("unexpected sampler"),
        ):
            points = mesh_io.sample_points(source, 48, 19)
            np.testing.assert_array_equal(points, mesh_io.sample_points(source, 48, 19))
            self.assertFalse(
                np.array_equal(points, mesh_io.sample_points(source, 48, 20))
            )
            self.assertTrue((points >= 0).all())
            self.assertTrue((points.sum(axis=1) <= 1.000001).all())
        with self.assertRaisesRegex(ValueError, "UID"):
            targets.geometry(a, self.test)
        d = targets.geometry(a, self.train)
        self.assertTrue(torch.isinf(d[2, :2]).all())
        self.assertGreater(d[0, 1].item(), 0)
        self.assertTrue(torch.equal(d.T, d))
        with patch(
            "roi18.mesh_io.sample_points", side_effect=AssertionError("cache miss")
        ):
            rev = targets.geometry(a, self.train[::-1])
            self.assertTrue(torch.equal(rev, d.flip([0, 1])))
            self.assertTrue(torch.equal(d[:2, :2], targets.geometry(a, self.train[:2])))
        a.test_cd = True
        targets.validate(a, self.test, test=True)
        a.samples = 4
        square = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]], dtype=float)
        narrow = square * [1, 0.5, 1] + 12
        with patch("roi18.mesh_io.sample_points", side_effect=[square, narrow]):
            held = targets.geometry(a, self.test, test=True)
        self.assertAlmostEqual(held[0, 1].item(), 2 * 0.25**2)
        self.assertEqual(len(list(a.cache_dir.rglob("*.npz"))), 3)


if __name__ == "__main__":
    unittest.main()
