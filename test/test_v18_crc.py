"""Regression tests for damaged ZIP members in V18. Uses synthetic OBJ content."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZIP_STORED, ZipFile

import torch

from roi18 import targets
from roi18.model import geometry_loss


class LossTest(unittest.TestCase):
    def test_mask_only_bad_cd_pairs(self):
        scores = torch.randn(3, 7, requires_grad=True)
        dist = torch.rand(3, 7)
        dist[0] = torch.inf
        dist[:, 2] = torch.inf
        eligible = torch.tensor([False, True, True, True, True, True, True])
        loss = geometry_loss(scores, dist, eligible)
        columns = [0, 1, 3, 4, 5, 6]
        ref = geometry_loss(scores[1:, columns], dist[1:, columns], eligible[columns])
        torch.testing.assert_close(loss, ref)
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertEqual(scores.grad[0].abs().sum().item(), 0)
        self.assertEqual(scores.grad[:, 2].abs().sum().item(), 0)
        self.assertGreater(scores.grad.abs().sum().item(), 0)
        scores.grad = None
        zero = geometry_loss(scores, torch.full_like(dist, torch.inf), eligible)
        zero.backward()
        self.assertEqual(zero.item(), 0)
        self.assertEqual(scores.grad.abs().sum().item(), 0)


@unittest.skipUnless(
    all(importlib.util.find_spec(x) for x in ("scipy", "trimesh")),
    "Optional geometry dependencies unavailable",
)
class CRC(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.a = SimpleNamespace(
            gt_mesh=root,
            cache_dir=root / "cache",
            data_root=root,
            samples=32,
            seed=42,
            teacher="cd",
            test_cd=True,
            skip_corrupt_gt=False,
            split="test",
            dino=None,
            gt_dino=None,
        )
        self.bad = "04256520/c8466c51d29e4782dc149927e19d9b07"
        self.train = ["04256520/id" + str(i) for i in range(6)] + [self.bad]
        self.held = ["04256520/t0", "04256520/t1"]
        (root / "annotations").mkdir()
        for split, keys in [("train", self.train), ("test", self.held)]:
            (root / f"annotations/core_{split}_list.txt").write_text("\n".join(keys))
        self.path = root / "04256520.zip"
        self.obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
        self.damage([self.bad])

    def damage(self, keys):
        with ZipFile(self.path, "w", compression=ZIP_STORED) as z:
            for k in self.train + self.held:
                z.writestr(k + "/models/model_normalized.obj", self.obj)
        data = bytearray(self.path.read_bytes())
        with ZipFile(self.path) as z:
            for key in keys:
                name = key + "/models/model_normalized.obj"
                data[z.getinfo(name).header_offset + 30 + len(name)] ^= 1
        self.path.write_bytes(data)

    def test_check_reads_through_crc(self):
        with patch.object(targets, "_arrays", return_value=()):
            with self.assertRaisesRegex(ValueError, "Bad CRC-32") as err:
                targets.validate(self.a, self.train)
            self.assertIn(self.bad, str(err.exception))
            self.assertIn(str(self.path), str(err.exception))
            self.a.skip_corrupt_gt = True
            targets.validate(self.a, self.train)
        self.assertFalse(self.a.cache_dir.exists())

    def test_valid_subset_cache_and_recovery(self):
        self.a.skip_corrupt_gt = True
        mat = targets.geometry(self.a, self.train)
        self.assertTrue(torch.isinf(mat[-1]).all())
        self.assertTrue(torch.isinf(mat[:, -1]).all())
        self.assertTrue(torch.isfinite(mat[:-1, :-1]).all())
        with patch(
            "roi18.mesh_io.sample_points", side_effect=AssertionError("cache miss")
        ):
            rev = targets.geometry(self.a, self.train[::-1])
            torch.testing.assert_close(rev, mat.flip([0, 1]))
        self.a.skip_corrupt_gt = False
        with self.assertRaisesRegex(ValueError, "Bad CRC-32"):
            targets.geometry(self.a, self.train)
        override = self.a.gt_mesh / self.bad / "models/model_normalized.obj"
        override.parent.mkdir(parents=True)
        override.write_bytes(self.obj)
        self.a.fixed_cd_exclusions = (self.bad,)
        torch.testing.assert_close(targets.geometry(self.a, self.train), mat)
        self.a.fixed_cd_exclusions = None
        self.assertTrue(torch.isfinite(targets.geometry(self.a, self.train)).all())

    def test_never_skip_heldout_or_new_resume_failures(self):
        self.a.skip_corrupt_gt = True
        self.damage([self.held[0], self.bad, self.train[0]])
        with self.assertRaisesRegex(ValueError, "Bad CRC-32"):
            targets.geometry(self.a, self.held, test=True)
        self.a.fixed_cd_exclusions = (self.bad,)
        with self.assertRaisesRegex(ValueError, "Bad CRC-32"):
            targets.geometry(self.a, self.train)

    def test_minimum_anchor_count(self):
        self.a.skip_corrupt_gt = True
        self.damage(self.train[:3])
        with self.assertRaisesRegex(ValueError, "at least 5"):
            targets.geometry(self.a, self.train)
