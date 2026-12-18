"""Checks for pre-import output and Bank progress on partial cohorts."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from train import common as train

ROOT = Path(__file__).resolve().parents[1]


class FakeBank(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.match_in = "roi"
        self.bank_h = torch.zeros(2, 35, 6, 4)
        self.bank_ok = torch.zeros(2, 35, dtype=torch.bool)

    def forward(self, x, frames, subjects, bank_init):
        assert bank_init and not self.training
        return {"bank_cur": x[:, None, None].expand(len(x), 6, 4)}


class BankLogTests(unittest.TestCase):
    def run_bank(self, interval):
        args = SimpleNamespace(stage="s3", device="cpu", bank_log_every=interval)
        dataset = SimpleNamespace(
            root=ROOT,
            subjects=["sub-0001", "sub-0006"],
            keys=list(range(35)),
            items=[(0, i) for i in range(35)] + [(1, i) for i in range(5)],
        )
        model, lines = FakeBank(), []
        with patch.object(train, "load_fmri", side_effect=lambda root, s, idx: torch.tensor(idx)):
            train.initialize_bank(model, dataset, args, log=lines.append)
        self.assertEqual(int(model.bank_ok.sum()), 40)
        self.assertTrue(model.training)
        self.assertEqual(int(model.bank_h[0, -1, 0, 0]), 34)
        return [s for s in lines if "개/초" in s]

    def test_counts_and_eta_include_partial_batch_and_unequal_sizes(self):
        rows = self.run_bank(1)
        self.assertEqual(len(rows), 4)
        self.assertIn("배치 1/3 | 16/35 (45.7%) | 전체 16/40 (40.0%)", rows[0])
        self.assertIn("배치 3/3 | 35/35 (100.0%) | 전체 35/40 (87.5%)", rows[2])
        self.assertIn("sub-0006 | 배치 1/1 | 5/5 (100.0%) | 전체 40/40 (100.0%)", rows[-1])
        self.assertTrue(rows[-1].endswith("남은 시간 00:00:00"))

    def test_log_interval_keeps_first_and_last_for_each_subject(self):
        rows = self.run_bank(5)
        self.assertEqual(len(rows), 3)
        self.assertIn("배치 1/3", rows[0])
        self.assertIn("배치 3/3", rows[1])
        self.assertIn("전체 40/40", rows[2])

    def test_json_stays_clean_and_interval_is_validated(self):
        for setting in ("--bank-log-every", "--bank_log_every"):
            cmd = [sys.executable, "prism.py", "s3", "--dry-run", setting]
            result = subprocess.run(
                cmd + ["3"], cwd=ROOT, capture_output=True, text=True, check=True
            )
            self.assertEqual(json.loads(result.stdout)["bank_log_every"], 3)
        bad = subprocess.run(cmd + ["0"], cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("bank_log_every", bad.stderr)

    def test_startup_before_yaml_error(self):
        with TemporaryDirectory() as tmp:
            cmd = [sys.executable, "prism.py", "--config", str(Path(tmp) / "absent.yaml"), "s3"]
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("S3 시작", proc.stdout.splitlines()[0])
        self.assertIn("YAML 읽는 중", proc.stdout)
        self.assertIn("Missing experiment YAML", proc.stderr)

    def test_early_failure_saved_before_first_training_step(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            args = SimpleNamespace(
                stage="s3",
                out_dir=folder,
                device="cpu",
                bs=2,
                workers=0,
                max_step=5,
                resume=False,
                seed=7,
                subs="sub-0001",
                app_tgt=None,
                tgt=folder,
            )
            with self.assertRaises(FileNotFoundError):
                train.run_training(args)
            text = (folder / "progress.log").read_text(encoding="utf-8")
            self.assertIn("외형 타깃 로딩 중", text)
            self.assertIn("[ERROR] FileNotFoundError", text)
            self.assertFalse((folder / "train_log.csv").exists())


if __name__ == "__main__":
    unittest.main()
