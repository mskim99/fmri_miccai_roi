"""Fast CPU regression tests for V18's frozen input boundary."""

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from preprocess import FRAMES
from roi18 import inputs
from train.model import EncoderConfig, fMRI_Encoder
from train.roi_masks import ROI_NAMES


class TestFrozenInputs(unittest.TestCase):
    def test_roi_isolated_before_attention(self):
        cfg = EncoderConfig(encoder_depth=3, embed_dim=16, num_heads=2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(15)
            enc = fMRI_Encoder(cfg).eval()
            scans = torch.randn(1, 2, 256, 256)
        layout = inputs._layout(np.eye(6, 256, dtype="f"), "cpu")

        def run(x):
            return inputs._encode(enc, x, layout, (1, 2, 3), False)

        full, roi = run(scans)
        self.assertEqual(roi.shape, (1, 6, 3, 8, 16))
        self.assertFalse(torch.allclose(roi[:, :, 0], roi[:, :, 2]))
        torch.testing.assert_close(roi, run(scans.flip(1))[1])
        changed = scans.clone()
        changed[:, :, :16, :16] *= -1
        full2, roi2 = run(changed)
        self.assertFalse(torch.allclose(full, full2))
        self.assertFalse(torch.allclose(roi[:, 0], roi2[:, 0]))
        torch.testing.assert_close(roi[:, 1:], roi2[:, 1:], atol=0, rtol=0)

    def test_split_integrity_and_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train = ["cat/1", "cat/2", "cat/3"]
            test = ["cat/4"]
            refs = train[:2]
            sub = "sub-0001"
            (root / "annotations").mkdir()
            for split, keys in (("train", train), ("test", test)):
                (root / f"annotations/core_{split}_list.txt").write_text(
                    "\n".join(keys)
                )
            for key in train + test:
                file = root / sub / "npy_data" / f"{key}.npy"
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            encoder = root / "encoder.pt"
            encoder.touch()
            a = SimpleNamespace(
                subjects=[sub],
                encoders={sub: encoder},
                data_root=root,
                encoder_config=asdict(EncoderConfig()),
                layers=(8, 16, 24),
                device="cpu",
                atlas_dir=None,
                roi_masks=root,
                g33_bs=1,
                tau=1.0,
                bf16=False,
                cache_dir=root / "cache",
            )

            def masks(used):
                np.savez(
                    root / f"{sub}.npz",
                    mask=np.eye(6, 256, dtype="f"),
                    subject=sub,
                    roi_names=ROI_NAMES,
                    used_keys=used,
                    train_keys=train,
                    frames=FRAMES,
                )

            masks(train)
            with self.assertRaisesRegex(ValueError, "used_keys"):
                inputs.validate(a, refs, test)
            masks(refs)
            inputs.validate(a, refs, train[2:])
            inputs.validate(a, refs, test)
            with self.assertRaisesRegex(ValueError, "one split"):
                inputs.validate(a, refs, refs + test)
            self.assertFalse(a.cache_dir.exists())

            def build(a, sub, refs, keys, folder, bf16):
                np.save(folder / "mask.npy", np.eye(6, 256, dtype="f"))
                for file, shape in inputs._FILES.items():
                    np.save(folder / file, np.zeros((len(keys), *shape), dtype="e"))

            with patch.object(inputs, "_build", side_effect=build) as mock:
                full, local, sig = inputs.prepare(a, refs, test)
                self.assertEqual(sig, inputs.prepare(a, refs, test)[2])
                self.assertFalse(full[0].flags.writeable or local[0].flags.writeable)
                mock.assert_called_once()
                with next(a.cache_dir.glob("*/mask.npy")).open("ab") as f:
                    f.write(b"x")
                with self.assertRaisesRegex(ValueError, "Corrupt"):
                    inputs.prepare(a, refs, test)
