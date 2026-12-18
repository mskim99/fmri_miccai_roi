"""G33 bank lifecycle and exact six-ROI peer profiles on synthetic frozen features."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf

from train import g33_bank as g33
from train.g33_feat import split_for_v4
from train.roi_masks import ROI_NAMES
from train.run_io import fingerprint


class G33BankTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.train = ["syn/" + uid for uid in "dbac"]
        self.test = ["syn/x", "syn/y"]
        self.ann = root / "annotations"
        self.ann.mkdir()
        for name, keys in (("train", self.train), ("test", self.test)):
            (self.ann / f"core_{name}_list.txt").write_text("\n".join(keys))
        self.target, self.peer = "sub-0001", "sub-0006"
        peers = [self.peer, self.target]  # target index is deliberately not zero
        encoder = root / "frozen.pt"
        encoder.write_bytes(b"vit")
        self.args = SimpleNamespace(
            out=root / "output",
            data_root=root,
            bank_dir=root / "output/shared",
            roi_masks=None,
            atlas_dir=root / "atlas",
            tau=1.0,
            hold=0.25,
            encoder_config=OmegaConf.create({"embed_dim": 8}),
            peers=peers,
            subs=[self.target],
            encoders=dict.fromkeys(peers, encoder),
            bs=2,
            log_every=2,
            device="cpu",
            resume=False,
        )
        self.args.atlas_dir.mkdir()
        self.inputs = self.args.out / self.target / "g33"
        selected, held = split_for_v4("abcd", self.args.hold)
        self.refs = [k for k in self.train if k.split("/")[1] in selected]
        self.held = ["syn/" + u for u in held]
        self.rows = {}
        gen = torch.Generator().manual_seed(140)
        for sub in peers:
            (self.args.atlas_dir / f"{sub}.npz").write_bytes(sub.encode())
            keys = self.train + self.test if sub == self.target else self.refs
            for key in keys:
                path = self.scan(sub, key)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fmri")
                x = torch.randn(6, 8, generator=gen)
                self.rows[sub, key] = torch.nn.functional.normalize(x - x.mean(-1, keepdim=True))
        self.calls, self.fits = [], []
        for name, fn in (("encode_batches", self.encode), ("mask_for_subject", self.mask)):
            mock = patch.object(g33, name, side_effect=fn)
            mock.start()
            self.addCleanup(mock.stop)

    def scan(self, subject, key):
        return self.args.data_root / subject / "npy_data" / f"{key}.npy"

    def mask(self, args, sub, refs):
        self.fits.append((sub, list(refs)))
        return torch.eye(6, 256)

    def encode(self, args, sub, encoder_path, mask, keys):
        self.assertFalse(torch.is_grad_enabled())
        self.calls.append((sub, list(keys)))
        for start in range(0, len(keys), args.bs):
            batch = keys[start : start + args.bs]
            if set(batch) - set(self.refs):
                self.assertTrue((args.bank_dir / "bank.pt").is_file())
            yield batch, torch.stack([self.rows[sub, key] for key in batch])

    def run_bank(self):
        with redirect_stdout(StringIO()) as stream:
            path = g33.run_g33(self.args)
        self.log = stream.getvalue()
        return path

    def check_profile(self, key):
        # Calculate the figure's explicit S_s - S_peer instead of using the
        # implementation's matrix-free identity to construct the expected value.
        own = torch.stack([self.rows[self.target, k] for k in self.refs], 1)
        similarities = own @ own.transpose(1, 2)
        if len(self.args.peers) > 1:
            peer = torch.stack([self.rows[self.peer, k] for k in self.refs], 1)
            similarities -= peer @ peer.transpose(1, 2)
        scores = (own * self.rows[self.target, key][:, None]).sum(-1)
        if key in self.refs:
            scores[:, self.refs.index(key)] = -torch.inf
        weights = scores.softmax(-1)
        profile = (weights[:, None] @ similarities).squeeze(1)
        if key in self.refs:
            profile[:, self.refs.index(key)] = 0
        split = self.inputs / ("train" if key in self.train else "test")
        filename = key.split("/")[1] + ".npy"
        for name, expected in (("weights", weights), ("profiles", profile)):
            actual = np.load(split / name / filename)
            self.assertEqual(actual.dtype, np.float32)
            np.testing.assert_allclose(actual, expected.numpy(), atol=1e-6)

    def test_shared_order_no_leakage_and_exact_peer_profiles(self):
        path = self.run_bank()
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(ck["bank_h"].shape, (2, 3, 6, 8))
        self.assertEqual(ck["subjects"], self.args.peers)
        self.assertEqual(ck["refs"], self.refs)
        self.assertEqual(ck["roi_names"], list(ROI_NAMES))
        self.assertTrue(ck["bank_ok"].all())
        self.assertEqual(self.fits, [(self.peer, self.refs), (self.target, self.refs)])
        self.assertEqual(self.calls, self.fits + [(self.target, self.held + self.test)])
        self.assertFalse((self.args.out / self.peer).exists())
        for key in self.train + self.test:
            self.check_profile(key)
        meta = json.loads((self.inputs / "manifest.json").read_text())
        self.assertEqual(meta["bank"], fingerprint([path]))
        self.assertEqual(meta["format"], "g33-roi-v1")
        self.assertEqual(meta["refs"], self.refs)
        self.assertEqual(meta["peers"], self.args.peers)
        self.assertIn("100.0%", self.log)

    def test_both_targets_keep_one_bank_and_separate_profiles(self):
        self.args.subs = list(self.args.peers)
        for key in self.held + self.test:
            self.scan(self.peer, key).write_bytes(b"peer")
            self.rows[self.peer, key] = self.rows[self.target, key].roll(1, dims=-1)
        path = self.run_bank()
        self.assertEqual(len(self.fits), 2)
        self.assertEqual(len(self.calls), 4)
        for sub in self.args.subs:
            folder = self.args.out / sub / "g33"
            meta = json.loads((folder / "manifest.json").read_text())
            self.assertEqual(meta["bank"], fingerprint([path]))
            self.assertEqual(meta["subject"], sub)
            self.assertEqual(
                len(list(folder.glob("*/profiles/*.npy"))), len(self.train + self.test)
            )
        a, b = (np.load(self.args.out / sub / "g33/test/profiles/x.npy") for sub in self.args.subs)
        self.assertFalse(np.array_equal(a, b))

    def test_single_subject_uses_own_similarity_only(self):
        self.args.peers = [self.target]
        self.run_bank()
        self.assertIn("peer contrast 생략", self.log)
        for key in self.train + self.test:
            self.check_profile(key)

    def test_resume_reuses_bank_and_repairs_only_missing_or_invalid_queries(self):
        path = self.run_bank()
        old_time = path.stat().st_mtime_ns
        self.calls.clear()
        self.fits.clear()
        self.args.resume = True
        self.run_bank()
        self.assertEqual(self.calls, [])
        (self.inputs / "train/profiles" / (self.refs[0].split("/")[1] + ".npy")).unlink()
        (self.inputs / "test/weights/y.npy").write_bytes(b"partial")
        self.run_bank()
        self.assertEqual(self.fits, [])
        self.assertEqual(self.calls, [(self.target, ["syn/y"])])
        self.assertEqual(path.stat().st_mtime_ns, old_time)
        self.check_profile(self.refs[0])
        self.check_profile("syn/y")

    def test_changed_peer_reference_or_corrupt_bank_cannot_be_reused(self):
        path = self.run_bank()
        self.args.resume = True
        original = path.read_bytes()
        path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            self.run_bank()
        path.write_bytes(original)
        self.scan(self.peer, self.refs[0]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed inputs"):
            self.run_bank()

    def test_invalid_inputs_fail_before_encoder(self):
        self.args.peers = [self.peer]
        with self.assertRaisesRegex(ValueError, "peer bank"):
            self.run_bank()
        self.args.peers.append(self.target)
        self.args.hold = 0.5
        with self.assertRaisesRegex(ValueError, "at least three"):
            self.run_bank()
        self.args.hold = 0.8
        with self.assertRaisesRegex(ValueError, "at least two"):
            self.run_bank()
        self.args.hold = 0.25
        self.scan(self.peer, self.refs[0]).unlink()
        with self.assertRaises(FileNotFoundError):
            self.run_bank()
        (self.ann / "core_test_list.txt").write_text("other/b")
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.run_bank()
        self.assertFalse(self.calls)
        self.assertFalse((self.args.bank_dir / "bank.pt").exists())
