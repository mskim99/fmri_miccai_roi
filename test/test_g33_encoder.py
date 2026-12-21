"""Independent G33 mask fitting, subject identity and frozen feature encoding."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from preprocess import FRAMES, load_fmri
from train import g33_encoder as g33
from train.model import EncoderConfig, fMRI_Encoder
from train.roi_masks import ROI_NAMES, P, fit_mask, patch_mean


class G33EncoderTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.subject = "sub-0008"
        self.args = SimpleNamespace(
            data_root=root,
            atlas_dir=root / "atlas",
            roi_masks=None,
            bank_dir=root / "bank",
            tau=0.8,
            log_every=1,
            bs=2,
            device="cpu",
            encoder_config=EncoderConfig(embed_dim=16, encoder_depth=1, num_heads=2),
        )
        self.train = ["cat/a", "cat/b", "cat/hold"]
        self.refs = self.train[:2][::-1]
        ann = root / "annotations"
        ann.mkdir()
        (ann / "core_train_list.txt").write_text("\n".join(self.train))
        (ann / "core_test_list.txt").write_text("cat/x")
        self.atlas = np.zeros((len(ROI_NAMES), P), np.float32)
        for r in range(len(ROI_NAMES)):
            self.atlas[r, 20 * r : 20 * r + 2] = [1.0, 0.5]
        self.args.atlas_dir.mkdir()
        self.source = self.args.atlas_dir / f"{self.subject}.npz"
        np.savez(self.source, atlas=self.atlas, subject=self.subject, roi_names=ROI_NAMES)
        self.folder = root / self.subject / "npy_data/cat"
        self.folder.mkdir(parents=True)
        rng = np.random.default_rng(25)
        for uid in "abx":
            np.save(
                self.folder / f"{uid}.npy", rng.standard_normal((8, 256, 256), dtype=np.float32)
            )
        self.output = self.args.bank_dir / "masks" / self.source.name
        self.vit = root / "encoder.pt"

    def test_train_only_fit_and_verified_reuse(self):
        with patch.object(g33, "load_fmri", wraps=load_fmri) as fetch:
            mask = g33.mask_for_subject(self.args, self.subject, self.refs)
        self.assertEqual([c.args[2] for c in fetch.call_args_list], self.refs)
        x = np.concatenate(
            [patch_mean(load_fmri(self.root, self.subject, k).numpy()) for k in self.refs]
        )
        expected, corr = fit_mask(x, self.atlas, tau=self.args.tau)
        self.assertEqual(mask.device.type, "cpu")
        self.assertEqual(mask.dtype, torch.float32)
        np.testing.assert_array_equal(mask.numpy(), expected)
        with np.load(self.output, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["affinity"], corr)
            self.assertEqual(list(z["roi_names"]), list(ROI_NAMES))
            self.assertEqual(list(z["frames"]), list(FRAMES))
            self.assertEqual(list(z["train_keys"]), self.train)
            self.assertEqual(list(z["used_keys"]), self.refs)
        self.args.roi_masks = self.output.parent
        self.args.atlas_dir = None
        self.args.bank_dir = self.root / "new"
        with patch.object(g33, "load_fmri", side_effect=AssertionError("Unexpected refit")):
            reused = g33.mask_for_subject(self.args, self.subject, self.refs[::-1])
        torch.testing.assert_close(reused, mask)
        self.assertEqual(
            (self.args.bank_dir / "masks" / self.source.name).read_bytes(), self.output.read_bytes()
        )

    def test_reject_test_refs_foreign_subject_and_stale_holdout(self):
        for refs in [self.refs + ["cat/x"], ["cat/a", "cat/a"], []]:
            with self.assertRaisesRegex(ValueError, "core_train"):
                g33.mask_for_subject(self.args, self.subject, refs)
        np.savez(self.source, atlas=self.atlas, subject="sub-0002", roi_names=ROI_NAMES)
        with self.assertRaisesRegex(ValueError, "Subject"):
            g33.mask_for_subject(self.args, self.subject, self.refs)
        self.args.atlas_dir = None
        self.args.roi_masks = self.source.parent
        for used in (self.train, ["cat/a", "cat/x"], None):
            np.savez(
                self.source,
                mask=self.atlas,
                subject=self.subject,
                roi_names=ROI_NAMES,
                train_keys=self.train,
                **({"used_keys": used} if used else {}),
            )
            with self.assertRaises(ValueError):
                g33.mask_for_subject(self.args, self.subject, self.refs)
        self.assertFalse(self.output.exists())

    def test_real_small_encoder_manual_masked_attention_and_normalization(self):
        torch.manual_seed(97)
        encoder = fMRI_Encoder(self.args.encoder_config).eval()
        torch.save(encoder.state_dict(), self.vit)
        mask = g33.mask_for_subject(self.args, self.subject, self.refs)
        keys = [*self.refs, "cat/x"]
        batches = list(g33.encode_batches(self.args, self.subject, self.vit, mask, keys))
        self.assertEqual([k for batch, _ in batches for k in batch], keys)
        rows = torch.cat([r for _, r in batches])
        self.assertEqual(rows.shape, (3, 6, 16))
        self.assertFalse(rows.requires_grad)
        self.assertEqual(rows.device.type, "cpu")
        self.assertEqual(rows.dtype, torch.float32)
        torch.testing.assert_close(rows.norm(dim=-1), torch.ones((3, 6)))
        torch.testing.assert_close(rows.mean(dim=-1), torch.zeros((3, 6)), atol=1e-6, rtol=0)
        # Independent forward for the final query's second ROI, including original patch positions.
        with torch.no_grad():
            scans = load_fmri(self.root, self.subject, keys[-1])[:, None]
            centered = scans - scans.mean((-2, -1), keepdim=True)
            x = centered / (scans.std((-2, -1), correction=0, keepdim=True) + 1e-6)
            patches = encoder.patch_embed(x)[:, 20:22] + encoder.pos_embed[:, 21:23]
            cls = (encoder.cls_token + encoder.pos_embed[:, :1]).expand(len(x), -1, -1)
            out = encoder.norm(encoder.blocks[0](torch.cat((cls, patches), 1)))[:, 1:]
            weights = mask[1, 20:22]
            pooled = (out * weights[None, :, None]).sum(1) / weights.sum()
            avg = F.layer_norm(pooled, (16,)).mean(0)
            expected = F.normalize(avg - avg.mean(), dim=0)
        torch.testing.assert_close(rows[-1, 1], expected, atol=1e-6, rtol=1e-5)

    def test_real_frozen_encoder_bank_and_query_cache(self):
        from train.g33_bank import run_g33

        args = self.args
        args.out = self.root / "output"
        args.bank_dir = args.out / "roi_bank"
        args.encoders = {self.subject: self.vit}
        args.subs = args.peers = [self.subject]
        args.resume = False
        args.train_only = True
        args.hold = 0.0
        self.root.joinpath("annotations/core_train_list.txt").write_text("\n".join(self.refs))
        test_file = self.root / "annotations/core_test_list.txt"
        test_file.unlink()
        state = fMRI_Encoder(args.encoder_config).state_dict()
        state["aggregation.bias"] = torch.zeros(4)
        torch.save({"model": {"module.fmri_encoder." + k: v for k, v in state.items()}}, self.vit)
        path = run_g33(args)
        cache = args.out / self.subject / "g33"
        self.assertFalse((cache / "test").exists())
        bank = torch.load(path, weights_only=True, map_location="cpu")
        for i, key in enumerate(self.refs):
            uid = key.split("/")[1]
            actual = np.load(cache / "train/queries" / f"{uid}.npy", allow_pickle=False)
            np.testing.assert_array_equal(actual, bank["bank_h"][0, i].numpy())
        test_file.write_text("cat/x")
        args.train_only = False
        args.resume = True
        with patch.object(g33, "load_fmri", wraps=load_fmri) as fetch:
            run_g33(args)
            run_g33(args)
        self.assertEqual([call.args[2] for call in fetch.call_args_list], ["cat/x"])
        actual = np.load(cache / "test/queries/x.npy", allow_pickle=False)
        self.assertEqual(actual.shape, (6, 16))
        np.testing.assert_allclose(np.linalg.norm(actual, axis=-1), 1, atol=1e-6)

    def test_reject_incomplete_encoder_weights(self):
        state = fMRI_Encoder(self.args.encoder_config).state_dict()
        del state["blocks.0.norm1.weight"]
        torch.save(state, self.vit)
        with self.assertRaisesRegex(ValueError, "blocks.0.norm1.weight"):
            g33._read_encoder(self.vit, self.args.encoder_config)

    def test_failed_fit_never_replaces_previous_mask(self):
        g33.mask_for_subject(self.args, self.subject, self.refs)
        previous = self.output.read_bytes()
        with patch.object(np, "savez_compressed", side_effect=OSError), self.assertRaises(OSError):
            g33.mask_for_subject(self.args, self.subject, self.refs)
        self.assertEqual(self.output.read_bytes(), previous)

    def test_invalid_mask_and_nonfinite_scan(self):
        with self.assertRaisesRegex(ValueError, "mask"):
            list(
                g33.encode_batches(self.args, self.subject, self.vit, torch.zeros(6, P), self.refs)
            )
        encoder = fMRI_Encoder(self.args.encoder_config)
        torch.save(encoder.state_dict(), self.vit)
        np.save(self.folder / "x.npy", np.full((8, 256, 256), np.nan, np.float32))
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            list(g33.encode_batches(self.args, self.subject, self.vit, self.atlas, ["cat/x"]))
