"""Offline tests for packed V4 occupancy preparation."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from train.v4_voxels import prepare_voxels


class VoxelPreparation(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.args = SimpleNamespace(data_root=root, gt_mesh=root / "GT", voxels=root / "voxels")
        (root / "annotations").mkdir()
        self.train = root / "annotations/core_train_list.txt"
        self.train.write_text("03001627/a\n")
        (root / "annotations/core_test_list.txt").write_text("03001627/b\n")

    def test_reuse_and_reject_corruption(self):
        self.args.voxels.mkdir()
        self.args.gt_mesh = None
        path = self.args.voxels / "a.npy"
        np.save(path, np.ones(32768, dtype=np.uint8))
        original = path.read_bytes()
        with patch("train.v4_voxels._surface_voxels") as create:
            prepare_voxels(self.args)
            create.assert_not_called()
        self.assertEqual(path.read_bytes(), original)
        np.save(path, np.ones(12, dtype=np.uint8))
        with self.assertRaises(ValueError):
            prepare_voxels(self.args)

    def test_missing_mesh_and_overlap(self):
        with self.assertRaisesRegex(FileNotFoundError, "03001627/a"):
            prepare_voxels(self.args)
        self.train.write_text("02691156/b\n")
        with self.assertRaisesRegex(ValueError, "test UID"):
            prepare_voxels(self.args)
        self.assertEqual(list(self.args.voxels.iterdir()), [])

    @unittest.skipUnless(find_spec("trimesh"), "optional trimesh package")
    def test_directory_and_zip_share_axes_seed_and_origin(self):
        # The normalized surface must be centered on z = 0, in voxel slice 32.
        uid = "1" * 31
        self.train.write_text(f"03001627/a\n03001627/{uid}\n")
        mesh = b"v 1 1 8\nv 7 1 8\nv 1 7 8\nf 1 2 3\n"
        obj = self.args.gt_mesh / "03001627/a/models/model_normalized.obj"
        obj.parent.mkdir(parents=True)
        obj.write_bytes(mesh)
        with ZipFile(self.args.gt_mesh / "03001627.zip", "w") as archive:
            archive.writestr(f"03001627/0{uid}/models/model_normalized.obj", mesh)
            archive.writestr("03001627/b/models/model_normalized.obj", b"invalid test mesh")
        prepare_voxels(self.args)
        packed = np.load(self.args.voxels / "a.npy")
        self.assertEqual(packed.shape, (32768,))
        self.assertEqual(packed.dtype, np.uint8)
        np.testing.assert_array_equal(np.load(self.args.voxels / f"{uid}.npy"), packed)
        grid = np.unpackbits(packed).reshape(64, 64, 64)
        self.assertTrue(grid[0, 0, 32])
        self.assertEqual(grid[:, :, 32].sum(), grid.sum())
        self.assertFalse((self.args.voxels / "b.npy").exists())
        obj.write_bytes(b"not an OBJ")
        (self.args.voxels / "a.npy").unlink()
        with self.assertRaisesRegex(ValueError, "03001627/a"):
            prepare_voxels(self.args)
        self.assertFalse((self.args.voxels / "a.npy").exists())
