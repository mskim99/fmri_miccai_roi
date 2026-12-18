"""Exercise V4 encz on CPU without downloading TRELLIS weights."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

from train import v4_targets as targets


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.batches = []

    def forward(self, grid, *, sample_posterior):
        assert not self.training and not torch.is_grad_enabled() and not sample_posterior
        assert grid.dtype == torch.float32 and grid.shape[1:] == (1, 64, 64, 64)
        self.batches.append(grid.numpy().copy())
        return torch.full((len(grid), 8, 16, 16, 16), 0.25, dtype=torch.float16)


class V4TargetTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.args = SimpleNamespace(
            data_root=root,
            voxels=root / "voxels",
            out=root / "zgt",
            bs=2,
            model="microsoft/TRELLIS-image-large",
            trellis_repo=None,
            device="cpu",
            resume=False,
        )
        self.args.voxels.mkdir()
        self.args.out.mkdir()
        annotations = root / "annotations"
        annotations.mkdir()
        (annotations / "core_train_list.txt").write_text("03001627/a\n03001627/b\n03001627/c\n")
        (annotations / "core_test_list.txt").write_text("03001627/test_only\n")
        for i, uid in enumerate(("a", "b", "c", "test_only")):
            grid = np.zeros((64, 64, 64), dtype=np.uint8)
            grid[3 + i, 15, 50] = 1
            np.save(self.args.voxels / f"{uid}.npy", np.packbits(grid))
        self.encoder = TinyEncoder()
        self.models = SimpleNamespace(from_pretrained=Mock(return_value=self.encoder))

    def encode(self):
        log = StringIO()
        with (
            redirect_stdout(log),
            patch("inference._trellis_class") as setup,
            patch.dict("sys.modules", trellis=SimpleNamespace(models=self.models)),
        ):
            targets.encode_v4_targets(self.args)
        return setup, log.getvalue()

    def test_train_only_rotation_mean_and_progress(self):
        setup, log = self.encode()
        setup.assert_called_once_with(self.args)
        self.models.from_pretrained.assert_called_once_with(
            "microsoft/TRELLIS-image-large/ckpts/ss_enc_conv3d_16l8_fp16"
        )
        self.assertIn("2/3", log)
        self.assertIn("3/3 (100.0%)", log)
        self.assertEqual([len(g) for g in self.encoder.batches], [2, 1])
        grids = np.concatenate(self.encoder.batches)
        for i, uid in enumerate(("a", "b", "c")):
            self.assertEqual(np.argwhere(grids[i]).tolist(), [[0, 3 + i, 13, 15]])
            result = self.args.out / f"{uid}.npy"
            self.assertTrue(targets.valid_v4_target(result))
            self.assertTrue((np.load(result) == 0.25).all())
        self.assertFalse((self.args.out / "test_only.npy").exists())

    def test_resume_repairs_invalid_files_and_skips_complete_run(self):
        self.args.resume = True
        self.args.model = str(self.args.data_root / "model") + "/"
        np.save(self.args.out / "a.npy", np.ones(targets.LATENT_SHAPE, np.float32))
        (self.args.out / "b.npy").write_bytes(b"truncated")
        np.save(self.args.out / "c.npy", np.full(targets.LATENT_SHAPE, np.nan, np.float32))
        self.encode()
        self.models.from_pretrained.assert_called_once_with(
            self.args.model + "ckpts/ss_enc_conv3d_16l8_fp16"
        )
        self.assertEqual(len(self.encoder.batches[0]), 2)
        self.assertTrue((np.load(self.args.out / "a.npy") == 1).all())
        setup, _ = self.encode()
        setup.assert_not_called()
        self.args.resume = False
        self.encode()
        self.assertTrue((np.load(self.args.out / "a.npy") == 0.25).all())

    def test_bad_inputs_and_overlapping_splits(self):
        path = self.args.voxels / "c.npy"
        path.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "c.npy"):
            self.encode()
        self.models.from_pretrained.assert_not_called()
        for data in (np.zeros(8, np.uint8), np.ones(32768, np.int32), np.zeros(32768, np.uint8)):
            np.save(path, data)
            with self.assertRaisesRegex(ValueError, "c.npy"):
                targets.load_voxel(path)
        (self.args.data_root / "annotations/core_test_list.txt").write_text("03001627/a\n")
        with self.assertRaisesRegex(ValueError, "test UID"):
            self.encode()

    def test_invalid_means_and_failed_write_do_not_replace_previous_data(self):
        path = self.args.out / "a.npy"
        np.save(path, np.ones(targets.LATENT_SHAPE, np.float32))
        previous = path.read_bytes()
        for value in (torch.zeros(2, 8), torch.full((2, 8, 16, 16, 16), float("inf"))):
            with (
                patch.object(self.encoder, "forward", return_value=value),
                self.assertRaisesRegex(ValueError, "posterior means"),
            ):
                self.encode()
        with patch("numpy.save", side_effect=OSError("disk full")), self.assertRaises(OSError):
            self.encode()
        self.assertEqual(path.read_bytes(), previous)
        self.assertEqual(list(self.args.out.iterdir()), [path])
