"""Storage failure and CLI checks for resumable S-3 checkpoints."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import prism
from train import common as train


class CheckpointTests(unittest.TestCase):
    def test_moving_latest_does_not_change_earlier_steps(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            latest = root / "model_latest.pt"
            first = root / "model_step1.pt"
            second = root / "model_step2.pt"
            train._save_checkpoint({"step": 1}, first, latest=latest)
            train._save_checkpoint({"step": 2}, second, latest=latest)
            self.assertEqual(torch.load(first, weights_only=True)["step"], 1)
            self.assertEqual(torch.load(latest, weights_only=True)["step"], 2)
            train._save_checkpoint({"step": 3}, latest)
            self.assertEqual(torch.load(second, weights_only=True)["step"], 2)
            self.assertEqual(torch.load(latest, weights_only=True)["step"], 3)

    def test_copy_fallback_on_filesystems_without_hard_links(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            latest = root / "model_latest.pt"
            numbered = root / "model_step2.pt"
            with patch.object(train.os, "link", side_effect=OSError("unsupported")):
                train._save_checkpoint({"step": 2}, numbered, latest=latest)
            self.assertEqual(numbered.read_bytes(), latest.read_bytes())
            self.assertFalse(numbered.samefile(latest))

    def test_failed_write_keeps_previous_checkpoint_and_cleans_temp(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            latest = root / "model_latest.pt"
            train._save_checkpoint({"step": 2}, latest)
            with patch.object(train.torch, "save", side_effect=OSError("no disk space")):
                with self.assertRaisesRegex(OSError, "no disk space"):
                    train._save_checkpoint({"step": 3}, root / "model_step3.pt", latest=latest)
            self.assertEqual(list(root.iterdir()), [latest])
            self.assertEqual(torch.load(latest, weights_only=True)["step"], 2)

    def test_numbered_resume_chooses_a_separate_run(self):
        cfg = prism.Settings()
        parser = prism.build_parser(cfg)
        args = parser.parse_args(["s3", "--resume-from", "s3/model_step2000.pt"])
        prism.train_settings(args, cfg)
        self.assertTrue(args.resume)
        self.assertIsNone(args.init_from)
        self.assertEqual(args.out_dir, cfg.outputs / "s3" / "from_model_step2000")
        args = parser.parse_args(["s3", "--resume_from", "x.pt", "--out_dir", "new"])
        prism.train_settings(args, cfg)
        self.assertEqual(args.out_dir, Path("new"))
        args = parser.parse_args(["s3", "--init_from", "x.pt", "--resume-from", "y.pt"])
        with self.assertRaisesRegex(ValueError, "--resume"):
            prism.train_settings(args, cfg)


if __name__ == "__main__":
    unittest.main()
