"""Exercise V15 G33 with a genuine full-field ViT stem on synthetic fMRI."""

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from preprocess import load_fmri
from train import v15_cache as cache
from train.model import EncoderConfig, fMRI_Encoder


class V15CacheTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = Path(td.name)
        self.subject = sub = "sub-0001"
        self.refs = ["02691156/z", "02691156/a"]
        self.held = ["02691156/b"]
        (root / "annotations").mkdir()
        (root / "annotations/core_train_list.txt").write_text("\n".join(self.held + self.refs))
        (root / "annotations/core_test_list.txt").write_text("02691156/never_load")
        rng = np.random.default_rng(1)
        for key in self.refs + self.held:
            path = root / sub / "npy_data" / f"{key}.npy"
            path.parent.mkdir(exist_ok=True, parents=True)
            frames = rng.standard_normal((8, 256, 256), dtype=np.float32)
            frames[:, 220:] = 0
            np.save(path, frames)
        atlas = root / "atlas"
        atlas.mkdir()
        np.savez(atlas / f"{sub}.npz", atlas=np.eye(6, 256))
        cfg = EncoderConfig(encoder_depth=0)
        self.encoder = fMRI_Encoder(cfg).eval()
        torch.save(self.encoder.state_dict(), root / "vit.pt")
        self.args = SimpleNamespace(
            data_root=root,
            subjects=[sub],
            encoders={sub: root / "vit.pt"},
            atlas_dir=atlas,
            roi_masks=None,
            tau=1.0,
            cache_dir=root / "frames",
            bank_dir=root / "base/roi_bank",
            resume=False,
            variant="base",
            g33_bs=2,
            device="cpu",
            encoder_config=asdict(cfg),
        )

    def test_full_field_train_only_and_variant_isolation(self):
        a = self.args
        rng = torch.get_rng_state()
        data = cache.prepare_cache(a, self.refs, self.held)
        torch.testing.assert_close(torch.get_rng_state(), rng)
        expected = cache.encode_frames(
            self.encoder,
            torch.stack(
                [load_fmri(a.data_root, self.subject, key) for key in self.refs + self.held]
            ),
        ).half()
        torch.testing.assert_close(data.batch([(0, 0), (0, 1), (0, 2)]), expected)
        torch.testing.assert_close(data.mean[0], expected[:2].double().mean((0, 1)).float())
        with np.load(a.bank_dir / "masks/sub-0001.npz") as z:
            self.assertEqual(z["used_keys"].tolist(), self.refs)
        with self.assertRaises(FileExistsError):
            cache.prepare_cache(a, self.refs, self.held)
        with patch.object(cache, "_read_encoder", side_effect=AssertionError("cache miss")):
            a.resume = True
            resumed = cache.prepare_cache(a, self.refs, self.held)
            self.assertEqual(data.identity, resumed.identity)
            a.variant = "ab"
            with self.assertRaises(ValueError):
                cache.prepare_cache(a, self.refs, self.held)
            a.resume = False
            a.bank_dir = a.data_root / "ab/roi_bank"
            new_run = cache.prepare_cache(a, self.refs, self.held)
            self.assertNotEqual(data.identity, new_run.identity)
            torch.testing.assert_close(new_run.masks, data.masks)
            self.assertTrue((a.bank_dir / "masks/sub-0001.npz").is_file())
        a.resume = True
        path = next(a.cache_dir.glob("*/tokens.npy"))
        with path.open("r+b") as stream:
            stream.seek(-1, 2)
            byte = stream.read(1)
            stream.seek(-1, 2)
            stream.write(bytes([byte[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, "Corrupted"):
            cache.prepare_cache(a, self.refs, self.held)

    def test_reject_leakage_before_build(self):
        with self.assertRaises(ValueError):
            cache.prepare_cache(self.args, self.refs, self.refs)
        with self.assertRaises(ValueError):
            cache.prepare_cache(self.args, self.refs, ["02691156/never_load"])
        self.assertFalse(self.args.bank_dir.exists())
        self.assertFalse(self.args.cache_dir.exists())


if __name__ == "__main__":
    unittest.main()
