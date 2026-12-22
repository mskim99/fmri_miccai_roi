"""Variant, attention export and resume checks without external model weights."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from preprocess import SYN
from train.g33_feat import _save_token
from train.pipeline import run_dir
from train.run_io import fingerprint, read_json, write_report
from train.v4_decoder import ROITokenDecoder
from train.v4_predict import load_decoder, predict, verify_predictions


class PredictionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.weights = self.root / "cd" / "decoder_3.pt"
        self.weights.parent.mkdir()
        self.bundle = dict(
            format="roi-prism-v14-v1",
            variant="cd",
            step=3,
            flow=dict(model="synthetic", rank=4, alpha=2.0),
            lora={"adapter": torch.zeros(4, 4)},
            bank="digest",
            network=dict(width=8, clip_dim=8, n_subjects=1, adapter_dim=4),
            subjects=["sub-0001"],
            model={"fixture": torch.zeros(1)},
        )

    def test_decoder_requires_the_matching_variant_and_flow_state(self):
        self.bundle.update(classes=SYN, text=F.normalize(torch.randn(len(SYN), 8)))
        torch.save(self.bundle, self.weights)
        self.assertEqual(load_decoder(self.weights, "cd", 3)["step"], 3)
        for variant, step in (("c", 3), ("c2", 3), ("cd", 4)):
            with self.assertRaises(ValueError):
                load_decoder(self.weights, variant, step)
        for changes in (
            dict(format="legacy"),
            dict(network=None),
            dict(network=self.bundle["network"] | {"adapter_dim": 0}),
            dict(text=torch.zeros(len(SYN), 8)),
            dict(flow={"model": "synthetic"}),
            dict(lora={}),
            dict(variant="c", lora=None),
            dict(variant="c", flow=None),
        ):
            bundle = self.bundle | changes
            torch.save(bundle, self.weights)
            with self.assertRaises(ValueError):
                load_decoder(self.weights, bundle["variant"], 3)
        torch.save(self.bundle | dict(variant="c", flow=None, lora=None), self.weights)
        self.assertIsNone(load_decoder(self.weights, "c", 3)["lora"])

    def test_v13_decoder_rejected_before_reading_bank_or_test_data(self):
        torch.save(self.bundle | {"format": "roi-prism-cd-v1"}, self.weights)
        args = SimpleNamespace(out=self.root, variant="cd", steps=3)
        with patch("train.g33_bank.load_bank", side_effect=AssertionError("Bank accessed")):
            with self.assertRaisesRegex(ValueError, "V14 decoder"):
                predict(args)

    def test_c2_rejects_clip_and_flow_metadata_and_relabeling(self):
        network = dict(width=8, clip_dim=None, n_subjects=1, adapter_dim=4)
        bundle = self.bundle | dict(
            variant="c2",
            flow=None,
            lora=None,
            network=network,
        )
        torch.save(bundle, self.weights)
        self.assertIsNone(load_decoder(self.weights, "c2", 3)["network"]["clip_dim"])
        for changes in (
            dict(variant="c"),
            dict(network=network | {"clip_dim": 8}),
            dict(network={k: v for k, v in network.items() if k != "clip_dim"}),
            dict(classes=SYN),
            dict(text=None),
            dict(flow=self.bundle["flow"]),
            dict(lora=self.bundle["lora"]),
        ):
            with self.subTest(keys=list(changes)):
                ckpt = bundle | changes
                torch.save(ckpt, self.weights)
                with self.assertRaises(ValueError):
                    load_decoder(self.weights, ckpt["variant"], 3)

    def test_cd_export_keeps_attention_and_repairs_only_damaged_tokens(self):
        self._check_export("cd")

    def test_c_export_keeps_attention_and_repairs_only_damaged_tokens(self):
        self._check_export("c")

    def test_c2_export_omits_clip_fields_and_repairs_only_damaged_tokens(self):
        self._check_export("c2")

    def _check_export(self, variant):
        sub, uids = "sub-0001", ["z", "y"]
        args = SimpleNamespace(
            out=self.root,
            data_root=self.root,
            subs=[sub],
            device="cpu",
            variant=variant,
            steps=3,
            limit=0,
            drop_roi="V2",
            resume=True,
            g33_bs=1,
        )
        bank = torch.randn(1, 5, 6, 8)
        ok = torch.ones(1, 5, dtype=torch.bool)
        state = dict(bank_h=bank, bank_ok=ok, subjects=[sub], refs=[f"train/{i}" for i in range(5)])
        network = dict(
            width=8, clip_dim=None if variant == "c2" else 8, n_subjects=1, adapter_dim=4
        )
        model = ROITokenDecoder(bank, ok, **network)
        self.bundle.update(
            model=model.state_dict(),
            bank="digest",
            network=network,
            subjects=[sub],
        )
        if variant != "cd":
            self.bundle.update(variant=variant, flow=None, lora=None)
        if variant != "c2":
            self.bundle.update(classes=SYN, text=F.normalize(torch.randn(len(SYN), 8)))
        weights = self.root / variant / self.weights.name
        weights.parent.mkdir(exist_ok=True)
        torch.save(self.bundle, weights)
        queries = torch.randn(2, 6, 8).numpy()
        folder = run_dir(args, sub) / "pred"
        with (
            patch("train.g33_bank.load_bank", return_value=(state, "digest")),
            patch("train.g33_bank.load_queries", return_value=queries),
            patch("train.v4_predict.read_keys", return_value=[f"test/{u}" for u in uids]),
            patch("train.v4_predict.log_line"),
        ):
            predict(args)
            verify_predictions(folder, weights, uids)
            self.assertEqual(folder.parent.name, f"{variant}_step_3_drop_V2")
            manifest = read_json(folder / "manifest.json")
            self.assertEqual(manifest["v4_mode"], variant)
            self.assertEqual(manifest["decoder_format"], "roi-prism-v14-v1")
            other = "c" if variant == "c2" else "c2"
            with self.assertRaises(ValueError):
                verify_predictions(folder, self.root / other / weights.name, uids)
            with self.assertRaises(ValueError):
                load_decoder(weights, other, 3)
            with np.load(folder / "analysis.npz", allow_pickle=False) as saved:
                self.assertEqual(list(saved["uids"]), uids)
                expected = {"uids", "roi_names", "global_attn", "patch_attn"}
                if variant != "c2":
                    expected.update(("classes", "sem_attn", "app_attn", "logits"))
                    self.assertEqual(list(saved["classes"]), SYN)
                    self.assertEqual(saved["logits"].shape, (len(uids), len(SYN)))
                self.assertEqual(set(saved.files), expected)
                for name, length in (("global_attn", 6), ("patch_attn", 1369)):
                    values = saved[name]
                    self.assertEqual(values.shape, (2, length, 6))
                    self.assertEqual(values.dtype, np.float32)
                    np.testing.assert_allclose(values.sum(-1), 1, atol=1e-6)
                    self.assertTrue((values[..., 1] == 0).all())
                initial = saved["patch_attn"]
            damaged = folder / "tokens/y.npy"
            damaged.write_bytes(b"partial")
            with patch("train.v4_predict._save_token", wraps=_save_token) as save:
                predict(args)
                predict(args)
                save.assert_called_once()
                self.assertEqual(save.call_args.args[0], damaged)
            verify_predictions(folder, weights, uids)
            with np.load(folder / "analysis.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(initial, saved["patch_attn"])
                if variant == "c2":
                    mixed = dict(saved, classes=SYN)
            if variant == "c2":
                analysis = folder / "analysis.npz"
                np.savez(analysis, **mixed)
                ready = folder / "ready.json"
                write_report(ready, read_json(ready) | dict(analysis=fingerprint([analysis])))
                with self.assertRaisesRegex(ValueError, "Inconsistent prediction metadata"):
                    predict(args)
            queries[0, 0, 0] += 1
            with self.assertRaisesRegex(ValueError, "Changed inputs"):
                predict(args)


if __name__ == "__main__":
    unittest.main()
