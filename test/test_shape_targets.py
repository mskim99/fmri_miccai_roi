"""D target preparation on CPU with real NumPy caches and a tiny TRELLIS stand-in."""

import json
import unittest
import zlib
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import BadZipFile, ZipFile

import numpy as np
import torch

from train import shape_targets as shapes

TRIANGLE = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.seen = []

    def forward(self, grid, *, sample_posterior):
        assert not self.training and not torch.is_grad_enabled()
        assert not self.weight.requires_grad and not sample_posterior
        assert grid.dtype == torch.float32 and grid.shape[1:] == (1, 64, 64, 64)
        self.seen.append(grid.numpy().copy())
        return torch.full((len(grid), *shapes.LATENT_SHAPE), 0.25, dtype=torch.float16)


class ShapeTargetsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = a = SimpleNamespace(
            data_root=root,
            voxels=root / "voxels",
            gt_mesh=root / "GT",
            zgt=None,
            out=root / "out",
            encz_bs=2,
            model="microsoft/TRELLIS-image-large/",
            trellis_repo=None,
            device="cpu",
            resume=False,
            hold=1 / 3,
            log_every=3,
        )
        a.voxels.mkdir()
        a.gt_mesh.mkdir()
        ann = root / "annotations"
        ann.mkdir()
        self.train = ann / "core_train_list.txt"
        self.test = ann / "core_test_list.txt"
        self.train.write_text("03001627/a\n03001627/b\n03001627/c\n")
        self.test.write_text("03001627/other\n")
        for i, uid in enumerate("abc"):
            grid = np.zeros((64, 64, 64), dtype=np.uint8)
            grid[3 + i, 15, 50] = 1
            np.save(a.voxels / f"{uid}.npy", np.packbits(grid))
        # A corrupt test-only cache entry must never be opened.
        (a.voxels / "other.npy").write_bytes(b"test")
        self.encoder = TinyEncoder()
        self.models = SimpleNamespace(from_pretrained=Mock(return_value=self.encoder))

    def prepare(self):
        with (
            redirect_stdout(StringIO()),
            patch("inference._trellis_class"),
            patch.dict("sys.modules", trellis=SimpleNamespace(models=self.models)),
        ):
            return shapes.prepare_shapes(self.args)

    def existing(self, uids):
        self.args.zgt = self.args.data_root / "v11"
        self.args.zgt.mkdir()
        for uid in uids:
            np.save(self.args.zgt / f"{uid}.npy", np.ones(shapes.LATENT_SHAPE, np.float32))
        return self.args.zgt

    def test_train_and_holdout_axes_latents_and_resume(self):
        a = self.args
        folder = self.prepare()
        self.assertEqual(folder, a.out / "zgt")
        self.models.from_pretrained.assert_called_once_with(
            "microsoft/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16"
        )
        self.assertEqual([len(grids) for grids in self.encoder.seen], [2, 1])
        for i, grid in enumerate(np.concatenate(self.encoder.seen)):
            self.assertEqual(np.argwhere(grid).tolist(), [[0, 3 + i, 13, 15]])
        with patch.object(shapes, "_latent", wraps=shapes._latent) as read:
            z, digest, mask = shapes.load_shapes(a, "abc")
        self.assertTrue(mask.all())
        self.assertEqual(read.call_count, 3)
        self.assertEqual(z.device.type, "cpu")
        self.assertEqual(z.dtype, torch.float32)
        self.assertEqual(z.shape, (3, 8, 16, 16, 16))
        self.assertTrue((z == 0.25).all())
        self.assertNotEqual(shapes.load_shapes(a, "cba")[1], digest)
        self.assertFalse((folder / "other.npy").exists())
        a.resume = True
        with patch.object(shapes, "_encode") as encode:
            self.assertEqual(self.prepare(), folder)
            encode.assert_not_called()
        a.model = "changed"
        with self.assertRaisesRegex(ValueError, "Changed inputs"):
            self.prepare()
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            shapes.load_shapes(a, "abc")

    def test_complete_external_without_gpu_or_voxels_and_content_hash(self):
        a = self.args
        src = self.existing("abc")
        a.device, a.voxels, a.gt_mesh = "cuda:0", None, None
        self.assertEqual(shapes.prepare_shapes(a), src)
        self.assertFalse(a.out.exists())
        original = shapes.load_shapes(a, "abc")[1]
        np.save(src / "a.npy", np.zeros(shapes.LATENT_SHAPE, np.float32))
        self.assertNotEqual(shapes.load_shapes(a, "abc")[1], original)
        for uids in (["a", "b", "other"], "abb", "ab"):
            with self.assertRaisesRegex(ValueError, "core_train_list"):
                shapes.load_shapes(a, uids)
        (src / "manifest.json").write_text('{"model":"wrong"}')
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            shapes.prepare_shapes(a)

    def test_reuse_partial_cache_without_touching_original(self):
        a = self.args
        src = self.existing("ab")
        (a.voxels / "a.npy").unlink()
        (a.voxels / "b.npy").write_bytes(b"obsolete")
        folder = self.prepare()
        self.assertEqual(folder, a.out / "zgt")
        self.assertEqual(sorted(p.name for p in src.iterdir()), ["a.npy", "b.npy"])
        self.assertEqual([len(grids) for grids in self.encoder.seen], [1])
        rows, _, mask = shapes.load_shapes(a, "cab")
        self.assertTrue(mask.all())
        self.assertTrue((rows[0] == 0.25).all())
        self.assertTrue((rows[1:] == 1).all())

    def test_read_only_cache_cannot_also_be_a_partial_destination(self):
        src = self.existing("ab")
        self.args.out = src
        with self.assertRaisesRegex(ValueError, "read-only"):
            self.prepare()
        self.assertEqual(sorted(p.name for p in src.iterdir()), ["a.npy", "b.npy"])

    @unittest.skipUnless(find_spec("trimesh"), "trimesh required for OBJ voxelization")
    def test_invalid_obj_does_not_create_voxel_or_load_encoder(self):
        a = self.args
        (a.voxels / "a.npy").unlink()
        path = a.gt_mesh / "03001627/a/models/model_normalized.obj"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"v 0 0 0\n")
        with self.assertRaisesRegex(ValueError, "03001627/a"):
            self.prepare()
        self.assertFalse((a.voxels / "a.npy").exists())
        self.models.from_pretrained.assert_not_called()

    def test_missing_or_overlapping_test_list_fails_first(self):
        self.test.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "core_test_list"):
            self.prepare()
        self.test.write_text("03001627/b\n")
        with self.assertRaisesRegex(ValueError, "test UID"):
            self.prepare()
        self.train.write_text("03001627/" + "a" * 30)
        self.test.write_text("03001627/00" + "a" * 30)
        with self.assertRaisesRegex(ValueError, "test UID"):
            self.prepare()
        self.models.from_pretrained.assert_not_called()

    def test_corrupt_latent_and_voxels_stop_before_model_load(self):
        for packed in (np.zeros(32768, np.uint8), np.ones(8, np.uint8), np.ones(32768, np.int8)):
            np.save(self.args.voxels / "c.npy", packed)
            with self.assertRaisesRegex(ValueError, "c.npy"):
                self.prepare()
        src = self.existing("abc")
        for mean in (
            np.full(shapes.LATENT_SHAPE, np.nan, np.float32),
            np.ones(shapes.LATENT_SHAPE, np.float16),
            np.ones(5, np.float32),
        ):
            np.save(src / "a.npy", mean)
            with self.assertRaisesRegex(ValueError, "a.npy"):
                self.prepare()
        (src / "a.npy").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "a.npy"):
            self.prepare()
        self.models.from_pretrained.assert_not_called()

    def test_missing_object_and_invalid_zip_are_fatal(self):
        a = self.args
        a.skip_corrupt_obj = True
        (a.voxels / "a.npy").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "03001627/a"):
            self.prepare()
        (a.gt_mesh / "03001627.zip").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "03001627/a"):
            self.prepare()
        self.models.from_pretrained.assert_not_called()

    def corrupt_zip(self, uids):
        path = self.args.gt_mesh / "03001627.zip"
        with ZipFile(path, "w") as archive:
            for uid in uids:
                (self.args.voxels / f"{uid}.npy").unlink()
                archive.writestr(f"03001627/{uid}/models/model_normalized.obj", TRIANGLE)
        path.write_bytes(path.read_bytes().replace(b"v 0 0 0", b"v 9 0 0"))
        return path

    def test_crc_opt_in_ledger_mask_and_repair(self):
        a = self.args
        source = self.corrupt_zip("a")
        before = source.read_bytes()
        with self.assertRaisesRegex(ValueError, "Bad CRC-32"):
            self.prepare()
        a.skip_corrupt_obj = True
        folder = self.prepare()
        self.assertFalse((folder / "a.npy").exists())
        self.assertFalse((a.voxels / "a.npy").exists())
        self.assertEqual(before, source.read_bytes())
        ledger = folder / "skipped_objs.json"
        data = json.loads(ledger.read_text())
        self.assertEqual(data["skipped"][0]["cause"], "crc32")
        rows, digest, mask = shapes.load_shapes(a, "cab")
        self.assertEqual(mask.tolist(), [True, False, True])
        self.assertEqual(mask.dtype, torch.bool)
        self.assertEqual(mask.device.type, "cpu")
        self.assertTrue((rows[1] == 0).all())
        a.resume = True
        self.prepare()
        self.models.from_pretrained.assert_called_once()
        self.assertEqual(shapes.load_shapes(a, "cab")[1], digest)
        a.skip_corrupt_obj = False
        with self.assertRaisesRegex(ValueError, "skip-corrupt-obj"):
            shapes.load_shapes(a, "cab")
        a.skip_corrupt_obj = True
        data["skipped"][0]["uid"] = "other"
        ledger.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "exclusion report"):
            shapes.load_shapes(a, "cab")
        np.save(a.voxels / "a.npy", np.ones(32768, dtype=np.uint8))
        self.prepare()
        _, repaired, mask = shapes.load_shapes(a, "cab")
        self.assertTrue(mask.all())
        self.assertNotEqual(digest, repaired)
        self.assertEqual(json.loads(ledger.read_text())["skipped"], [])

    def test_corrupt_train_members_cannot_leave_only_holdout(self):
        a = self.args
        a.skip_corrupt_obj = True
        train, _ = shapes.split_for_v4("abc", a.hold)
        self.corrupt_zip(train)
        with self.assertRaisesRegex(ValueError, "No valid training"):
            self.prepare()
        self.models.from_pretrained.assert_not_called()

    def test_only_crc_and_deflate_member_failures_are_excludable(self):
        a = self.args
        a.skip_corrupt_obj = True
        self.corrupt_zip("b")
        with patch.object(ZipFile, "read", side_effect=BadZipFile("Bad magic number")):
            with self.assertRaisesRegex(ValueError, "Bad magic number"):
                self.prepare()
        with patch.object(ZipFile, "read", side_effect=zlib.error("invalid distance")):
            folder = self.prepare()
        data = json.loads((folder / "skipped_objs.json").read_text())
        self.assertEqual(data["skipped"][0]["cause"], "deflate")

    @unittest.skipUnless(find_spec("trimesh"), "trimesh required for OBJ voxelization")
    def test_loose_and_zipped_shape_sources(self):
        a = self.args
        for uid in "ab":
            (a.voxels / f"{uid}.npy").unlink()
        path = a.gt_mesh / "03001627/a/models/model_normalized.obj"
        path.parent.mkdir(parents=True)
        path.write_bytes(TRIANGLE)
        with ZipFile(a.gt_mesh / "03001627.zip", "w") as archive:
            archive.writestr(r"03001627\b\models\model_normalized.obj", TRIANGLE)
            archive.writestr("03001627/other/models/model_normalized.obj", b"bad")
        self.prepare()
        packed = np.load(a.voxels / "a.npy")
        self.assertEqual(packed.shape, (32768,))
        self.assertTrue(packed.any())
        np.testing.assert_array_equal(packed, np.load(a.voxels / "b.npy"))

    def test_invalid_means_are_never_published(self):
        for means in (torch.ones(2, 8), torch.full((2, *shapes.LATENT_SHAPE), float("inf"))):
            with (
                patch.object(self.encoder, "forward", return_value=means),
                self.assertRaisesRegex(ValueError, "posterior means"),
            ):
                self.prepare()
        self.assertFalse((self.args.out / "zgt/a.npy").exists())
