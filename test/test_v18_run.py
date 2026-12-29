"""Run-management and end-to-end scoring contracts for both variants."""

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import normalize, one_hot

from roi18.engine import Triplets, _exclusive, _hash, _write, _restore
from roi18.model import Bank, V18
from roi18.inference import predictions, _controls
from roi18.metrics import score
from preprocess import SYN


class TestRuns(unittest.TestCase):
    def test_sampler_coverage_and_resume(self):
        labels = torch.tensor([0] * 7 + [1] * 9 + [2] * 10)
        sampler = Triplets(labels, 17)
        for epoch in range(3):
            found = set()
            for i in range(sampler.size):
                step = epoch * sampler.size + i
                ids = sampler.get(step)
                self.assertEqual(len(set(ids)), 3)
                self.assertEqual(labels[ids].unique().numel(), 1)
                np.testing.assert_array_equal(ids, Triplets(labels, 17).get(step))
                found.update(ids)
            self.assertEqual(found, set(range(len(labels))))

    def test_bank_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            a = SimpleNamespace(
                subjects=["x"], variant="a", out=folder, width=8, device="cpu"
            )
            refs = ["02691156/foo", "02691156/bar"]
            labels = torch.tensor([0, 0])
            net = V18("a", 1, 8, dim=12, tokens=10)
            keys = torch.rand(1, 2, 6, 8, 8)
            p = folder / "roi_bank" / "bank.pt"
            with _exclusive(folder, False):
                _write(
                    p,
                    dict(
                        run_id="one",
                        variant="a",
                        refs=refs,
                        labels=labels,
                        subjects=["x"],
                        values=None,
                    ),
                )
                with self.assertRaisesRegex(ValueError, "active"):
                    with _exclusive(folder, True):
                        pass
            with self.assertRaisesRegex(ValueError, "empty"):
                with _exclusive(folder, False):
                    pass
            meta = dict(run_id="one", bank_sha256=_hash(p))
            snap = dict(
                run_id="one", variant="a", model=net.state_dict(), keys=keys, step=3
            )
            _write(folder / "decoder_3.pt", snap)
            restored = _restore(a, refs, labels, meta, 3, net)
            torch.testing.assert_close(restored.keys, keys)
            snap["run_id"] = "two"
            _write(folder / "decoder_3.pt", snap)
            with self.assertRaisesRegex(ValueError, "identity"):
                _restore(a, refs, labels, meta, 3, net)

    def test_diagnostic_main_and_donors(self):
        n = 6
        keys = [SYN[i % 2] + "/id" + str(i) for i in range(n)]
        cats, donors = _controls(keys, 10, len(SYN))
        self.assertTrue((donors != np.arange(n)).all())
        np.testing.assert_array_equal(cats, cats[donors])
        rng = np.random.default_rng(1)
        full = [rng.normal(size=(n, 257, 12)).astype(np.float16)]
        local = [rng.normal(size=(n, 6, 3, 8, 12)).astype(np.float16)]
        truth = rng.normal(size=(n, 10, 12)).astype(np.float16)
        a = SimpleNamespace(
            subjects=["sub-0001"],
            batch_size=4,
            device="cpu",
            layers=[8, 16, 24],
            seed=10,
        )
        for name in ("a", "ab"):
            with (
                tempfile.TemporaryDirectory() as tmp,
                torch.random.fork_rng(devices=[]),
            ):
                torch.manual_seed(31)
                path = Path(tmp)
                net = V18(name, 1, 8, dim=12, tokens=10).eval()
                net.mean_dino.copy_(torch.randn(10, 12))
                bank = Bank(
                    normalize(torch.randn(1, 14, 6, 8, 8), dim=-1),
                    one_hot(torch.arange(14) % 2, len(SYN)).float(),
                    torch.randn(14, 16, 128) if name == "ab" else None,
                )
                a.command = "evaluate"
                plain = predictions(a, net, bank, full, local, keys, path / "plain")[0]
                a.command = "diagnose"
                diag = predictions(a, net, bank, full, local, keys, path / "diag")[0]
                np.testing.assert_array_equal(plain["pred"], diag["pred"])
                np.testing.assert_array_equal(plain["logits"], diag["logits"])
                self.assertEqual(len(diag["arms"]), 12)
                np.testing.assert_array_equal(
                    diag["arms"]["no_roi"],
                    np.broadcast_to(net.mean_dino.half().numpy(), truth.shape),
                )
                row = score(
                    path / "report", a.subjects, keys, truth, [diag], True, draws=50
                )
                self.assertEqual(
                    row, score(path / "eval", a.subjects, keys, truth, [plain])
                )
                with (path / "report" / "rsa_changes.csv").open(
                    encoding="utf-8-sig"
                ) as f:
                    transitions = {(r["before"], r["after"]) for r in csv.DictReader(f)}
                self.assertIn(("vit_1_block_8", "query"), transitions)
                self.assertIn(("query", "direct"), transitions)
                self.assertIn(("profile", "retrieved"), transitions)
                self.assertNotIn(("direct", "retrieved"), transitions)
