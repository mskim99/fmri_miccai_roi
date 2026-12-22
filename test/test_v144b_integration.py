"""CPU test of joint V14-4B training, exact resumption and fMRI-only prediction."""

import csv
import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from preprocess import SYN
from test import test_cd_integration as fixtures
from train.clip_block import CLIPTail
from train.g33_bank import run_g33
from train.g33_feat import TOKEN_SHAPE
from train.roi_masks import ROI_NAMES
from train.v4_decoder import GLOBAL, PATCHES
from train.v4_predict import load_decoder, predict, verify_predictions
from train.v4_train import train


def tiny_text(model_name, pretrained, rank):
    if (model_name, pretrained, rank) != ("ViT-H-14", "laion2b_s32b_b79k", 2):
        raise AssertionError("Unexpected CLIP source or LoRA rank")
    spec = dict(width=8, heads=2, out_dim=3, rank=rank, causal=True)
    return spec, CLIPTail(**spec), F.normalize(torch.randn(len(SYN), 3), dim=-1)


class SemanticOnlyTrainingTests(unittest.TestCase):
    def setUp(self):
        fixture = self.fixture = fixtures.CDIntegrationTests()
        self.addCleanup(fixture.doCleanups)
        fixture.build_fixture("v144b")
        self.a = a = fixture.args
        self.root = fixture.training
        a.clip_rank, a.app_weight = 2, None
        a.accum, a.bs = 1, 3
        a.frames.rename(a.frames.with_name("hidden_frames"))
        # Neither the original image teacher nor the structure flow should be needed.
        # Avoid replacing sys.modules as a whole across lazy optimizer imports.
        for name in ("open_clip", "trellis"):
            if name in sys.modules:
                self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
            else:
                self.addCleanup(sys.modules.pop, name, None)
            sys.modules[name] = None
        stdout = redirect_stdout(StringIO())
        stdout.__enter__()
        self.addCleanup(stdout.__exit__, None, None, None)
        for mocker in (
            patch("train.g33_bank.encode_batches", new=fixture.encode),
            patch("train.v4_train.build_flow", side_effect=AssertionError("Flow used")),
            patch("train.clip_targets.load_clip", side_effect=AssertionError("Image targets read")),
            patch("train.clip_block.load_pair", side_effect=AssertionError("Vision branch used")),
        ):
            mocker.start()
            self.addCleanup(mocker.stop)
        run_g33(a)

    def check_log(self):
        with (self.root / "train_log.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["step"] for r in rows], ["1", "2"])
        for step, row in enumerate(rows, 1):
            self.assertEqual(row["phase"], "joint")
            for sub in self.a.subs:
                self.assertEqual(int(row[f"seen_{sub}"]), step)
            for prefix in ("", "val_"):
                self.assertNotIn(prefix + "flow", row)
                self.assertNotIn(prefix + "appearance", row)
                self.assertTrue(0.0 <= float(row[prefix + "accuracy"]) <= 1.0)
                semantic = float(row[prefix + "semantic"])
                dino = float(row[prefix + "dino"])
                self.assertGreater(semantic, 0)
                self.assertGreater(dino, 0)
                parts = sum(float(row[prefix + k]) for k in ("dino_global", "dino_residual"))
                # The fixture sets all active loss multipliers to one.
                self.assertAlmostEqual(dino, parts, places=5)
                self.assertAlmostEqual(float(row[prefix + "loss"]), semantic + dino, places=5)

    def check_export(self):
        a = self.a
        sub = a.subs[0]
        suffix = f"_drop_{a.drop_roi}" if a.drop_roi else ""
        folder = a.out / sub / f"v144b_step_2{suffix}" / "pred"
        verify_predictions(folder, self.root / "decoder_2.pt", self.fixture.test_uids)
        with np.load(folder / "analysis.npz", allow_pickle=False) as z:
            shapes = {
                "sem_attn": (2, 6),
                "global_attn": (2, GLOBAL + 1, 6),
                "patch_attn": (2, PATCHES, 6),
            }
            self.assertEqual(set(z.files), {"uids", "roi_names", "classes", "logits", *shapes})
            self.assertEqual(list(z["uids"]), self.fixture.test_uids)
            self.assertEqual(list(z["classes"]), SYN)
            self.assertEqual(list(z["roi_names"]), list(ROI_NAMES))
            self.assertEqual(z["logits"].shape, (2, len(SYN)))
            self.assertTrue(np.isfinite(z["logits"]).all())
            for name, shape in shapes.items():
                self.assertEqual(z[name].shape, shape)
                np.testing.assert_allclose(z[name].sum(-1), 1.0, atol=1e-6)
                if a.drop_roi:
                    self.assertTrue((z[name][..., ROI_NAMES.index(a.drop_roi)] == 0).all())
        token = np.load(folder / "tokens/y.npy", allow_pickle=False)
        self.assertEqual(token.shape, TOKEN_SHAPE)
        self.assertEqual(token.dtype, np.float16)
        self.assertTrue(np.isfinite(token).all())
        return token

    def test_train_resume_and_predict_without_appearance_or_prior_decoder(self):
        a = self.a
        self.assertFalse(list(a.out.rglob("decoder_*.pt")))
        with patch("train.clip_block.load_text", side_effect=tiny_text) as loader:
            train(a)
        loader.assert_called_once()
        first = load_decoder(self.root / "decoder_1.pt", "v144b", 1)
        self.assertEqual(first["classes"], SYN)
        self.assertEqual(first["network"]["clip_spec"]["rank"], 2)
        self.assertEqual(first["text"].shape, (len(SYN), 3))
        self.assertIsNone(first["flow"])
        self.assertIsNone(first["lora"])  # This field is reserved for TRELLIS adapters.
        self.assertFalse(any("appearance" in k for k in first["model"]))
        self.assertNotIn("app_weight", json.loads((self.root / "manifest.json").read_text()))
        self.assertFalse((a.out / "clip/targets.pt").exists())
        self.assertFalse(a.zgt.exists())
        for other in ("c", "c2", "cd", "v143"):
            with self.assertRaises(ValueError):
                load_decoder(self.root / "decoder_1.pt", other, 1)

        a.steps, a.resume = 2, True
        with patch("train.clip_block.load_text", side_effect=AssertionError("Text reloaded")):
            with patch.object(a, "sem_weight", 0.5), self.assertRaises(ValueError):
                train(a)
            with patch.object(a, "clip_rank", 1), self.assertRaises(ValueError):
                train(a)
            train(a)
        self.check_log()
        path = self.root / "decoder_2.pt"
        resumed = load_decoder(path, "v144b", 2)
        torch.testing.assert_close(resumed["text"], first["text"], atol=0, rtol=0)
        self.assertFalse(torch.equal(first["model"]["adapter.up"], resumed["model"]["adapter.up"]))

        self.root.rename(a.out / "resumed")
        a.cache_dino, a.resume = False, False
        with patch("train.clip_block.load_text", side_effect=tiny_text):
            train(a)
        straight = load_decoder(path, "v144b", 2)
        torch.testing.assert_close(straight["model"], resumed["model"], atol=0, rtol=0)

        for scan in self.fixture.test_scans:
            np.save(scan, np.zeros((8, 256, 256), dtype=np.uint8))
        a.train_only, a.resume = False, True
        run_g33(a)
        a.dino.rename(a.dino.with_name("hidden_dino"))
        a.subs = [a.subs[-1]]
        with patch("train.clip_block.load_text", side_effect=AssertionError("Text reloaded")):
            predict(a)
            full = self.check_export()
            a.drop_roi = "V2"
            predict(a)
            self.assertFalse(np.array_equal(full, self.check_export()))
