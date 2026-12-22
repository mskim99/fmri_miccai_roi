"""Offline import of a v13 G33 snapshot into a separate V14 experiment."""

from types import SimpleNamespace
import unittest

import numpy as np

from test import test_g33_bank as fixtures
from train import g33_bank as g33
from train.run_io import fingerprint


class ReuseG33Tests(unittest.TestCase):
    def setUp(self):
        # Build the old format through the normal G33 code using a tiny frozen ViT stub.
        self.old = fixtures.G33BankTests()
        self.addCleanup(self.old.doCleanups)
        self.old.setUp()
        a = self.old.args
        self.source = a.out
        self.args = SimpleNamespace(
            out=a.out.with_name("v14"),
            subs=a.subs,
            peers=a.peers,
            hold=a.hold,
            data_root=a.data_root,
        )
        self.target = self.args.out / self.old.target / "g33"

    def reuse(self):
        return g33.reuse_g33(self.args, self.source)

    def test_exact_bank_and_queries_without_raw_inputs(self):
        old = self.old
        bank = old.run_bank()
        before = fingerprint(sorted(p for p in self.source.rglob("*") if p.is_file()))
        old.calls.clear()
        old.fits.clear()
        old.args.encoders[old.target].unlink()
        for sub in old.args.peers:
            (old.args.atlas_dir / f"{sub}.npz").unlink()
        for key in old.train + old.test:
            old.scan(old.target, key).unlink()
        self.assertEqual(self.reuse().read_bytes(), bank.read_bytes())
        state, digest = g33.load_bank(self.args)
        for split, keys in (("train", old.held), ("test", old.test)):
            uids = [key.split("/")[1] for key in keys]
            rows = g33.load_queries(self.target, old.target, state, digest, split, uids)
            for key, row in zip(keys, rows):
                np.testing.assert_array_equal(row, old.rows[old.target, key].numpy())
        cached = self.target / "test/queries/x.npy"
        cached.write_bytes(b"damaged")
        self.reuse()
        np.testing.assert_array_equal(np.load(cached), old.rows[old.target, old.test[0]].numpy())
        self.assertFalse(old.calls or old.fits)
        self.assertEqual(
            before,
            fingerprint(sorted(p for p in self.source.rglob("*") if p.is_file())),
        )

    def test_no_holdout_training_needs_only_the_bank(self):
        self.args.hold = self.old.args.hold = 0.0
        self.args.peers = self.old.args.peers = self.args.subs
        self.old.refs = self.old.train
        self.args.train_only = self.old.args.train_only = True
        self.old.run_bank()
        self.old.inputs.rename(self.old.inputs.with_name("unavailable"))
        self.assertTrue(self.reuse().is_file())
        self.assertFalse(self.target.exists())

    def test_extend_train_only_and_reject_changed_test_queries(self):
        self.old.run_bank()
        self.args.train_only = True
        self.reuse()
        self.assertFalse((self.target / "test").exists())
        self.args.train_only = False
        path = self.old.inputs / "test/queries/x.npy"
        original = path.read_bytes()
        path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Invalid G33 test query"):
            self.reuse()
        self.assertFalse((self.target / "test/ready.json").exists())
        path.write_bytes(original)
        self.reuse()
        self.assertTrue((self.target / "test/ready.json").is_file())

    def test_wrong_experiment_or_split_fails_before_training(self):
        bank = self.old.run_bank()
        with self.assertRaisesRegex(ValueError, "separate"):
            g33.reuse_g33(self.old.args, self.source)
        self.args.peers = self.args.peers[::-1]
        with self.assertRaisesRegex(ValueError, "subjects"):
            self.reuse()
        self.args.peers = self.old.args.peers
        self.args.hold = 0
        with self.assertRaisesRegex(ValueError, "hold"):
            self.reuse()
        self.args.hold = self.old.args.hold
        bank.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "Inconsistent G33 bank"):
            self.reuse()
        self.assertFalse(self.args.out.exists())
