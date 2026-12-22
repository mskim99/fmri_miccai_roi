"""Read-only cache and run isolation tests. No PyTorch or teacher dependency."""

import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from train.g33_feat import TOKEN_SHAPE
from train.pipeline import _dino, execute
from train.run_io import DECODER_FORMAT, check_decoder_run, fingerprint, write_report


class DinoCacheTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        ann = root / "annotations"
        ann.mkdir()
        (ann / "core_train_list.txt").write_text("syn/a\nsyn/b\n")
        (ann / "core_test_list.txt").write_text("syn/test\n")
        self.args = Namespace(
            data_root=root,
            view=0,
            thr=235,
            frames=root / "frames",
            dino=root / "dino",
            dino_read_only=True,
            out=root / "result",
            variant="c",
            dry_run=False,
        )

    def test_complete_cache_is_immutable_without_frames(self):
        folder = self.args.dino
        folder.mkdir()
        for name in ("a", "b"):
            np.save(folder / name, np.ones(TOKEN_SHAPE, dtype=np.float16))
        before = fingerprint(sorted(folder.iterdir()))
        with patch.dict("sys.modules", {"inference": None}):
            _dino(self.args)
        self.assertEqual(before, fingerprint(sorted(folder.iterdir())))
        self.assertFalse((folder / "test.npy").exists())

    def test_no_new_cache_or_extraction_on_missing_or_invalid_targets(self):
        folder = self.args.dino
        with self.assertRaisesRegex(FileNotFoundError, "Read-only DINO"):
            _dino(self.args)
        self.assertFalse(folder.exists())
        folder.mkdir()
        path = folder / "a.npy"
        for bad in (
            np.zeros((1,)),
            np.zeros(TOKEN_SHAPE, np.float32),
            np.full(TOKEN_SHAPE, np.nan, np.float16),
        ):
            np.save(path, bad)
            with self.assertRaisesRegex(ValueError, "Incompatible DINO"):
                _dino(self.args)
        self.assertEqual(list(folder.iterdir()), [path])

    def test_old_run_stops_before_any_worker(self):
        folder = self.args.out / "c"
        write_report(folder / "manifest.json", {"format": "roi-prism-cd-v1"})
        with patch("train.pipeline._show"), patch("train.pipeline.subprocess.run") as worker:
            with self.assertRaisesRegex(ValueError, "fresh --out"):
                execute(self.args, ["g33", "clip", "dino", "v4"])
            worker.assert_not_called()
        write_report(folder / "manifest.json", {"format": DECODER_FORMAT})
        check_decoder_run(folder)

    def test_recipe_change_and_train_test_overlap_rejected(self):
        a = self.args
        recipe = a.dino / "roi_prism_dino.json"
        write_report(recipe, {"view": 2})
        with self.assertRaisesRegex(ValueError, "preprocessing changed"):
            _dino(a)
        (a.data_root / "annotations/core_test_list.txt").write_text("syn/a\n")
        with self.assertRaisesRegex(ValueError, "test UID"):
            _dino(a)
