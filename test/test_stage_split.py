"""Small deterministic checks for the separate S-3 and A-19 entry points."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from train import common as train
from train import train_a19
from train import train_s3
from train.model import EncoderConfig, fMRI_Encoder
from train.model_a19 import A19Model
from train.model_s3 import S3Model
from preprocess import SYN
from train.roi_masks import ROI_NAMES
from train.roi_model import from_checkpoint

ROOT = Path(__file__).resolve().parents[1]


class EntryPoints(unittest.TestCase):
    def test_stage_dispatch(self):
        for name, module in (("s3", train_s3), ("a19", train_a19)):
            args = SimpleNamespace(stage=name)
            with patch.object(module, "train") as run:
                train._run_training(args, print)
                run.assert_called_once_with(args, print)

    def test_direct_cli_defaults_match_prism(self):
        for stage in ("s3",):

            def dry_run(*cmd):
                output = subprocess.check_output(
                    [sys.executable, *cmd, "--config", "mind3d_pp.yaml", "--dry-run"],
                    text=True,
                    cwd=ROOT,
                )
                return json.loads(output)

            expected = dry_run("prism.py", stage)
            self.assertEqual(dry_run(f"train/train_{stage}.py"), expected)
            self.assertEqual(dry_run("-m", "train.train_s3"), expected)

    def test_legacy_no_mask_path(self):
        data = SimpleNamespace(
            encoders=[None],
            subjects=["sub-0001"],
            dataset=SimpleNamespace(keys=["a", "b"]),
            masks=None,
        )
        args = SimpleNamespace(bank_c=4, bank_lam=0.9, device="cpu")
        for stage, matching in ((train_s3, "bank"), (train_a19, "sem")):
            with patch.object(stage, "Prism") as legacy:
                stage.build_model(data, args)
                self.assertEqual(legacy.call_args.kwargs["match_in"], matching)
                self.assertEqual(legacy.call_args.kwargs["bank_temp"], matching == "sem")


class StageGraph(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        enc = fMRI_Encoder(EncoderConfig(embed_dim=16, encoder_depth=1, num_heads=2))
        masks = torch.zeros(2, 6, 256)
        for roi in range(6):
            masks[:, roi, 5 * roi : 5 * roi + 5] = 1
        self.data = SimpleNamespace(
            encoders=[enc, enc],
            subjects=["sub-0001", "sub-0006"],
            dataset=SimpleNamespace(keys=[f"03001627/ref{i}" for i in range(5)]),
            masks=masks,
        )
        self.args = SimpleNamespace(
            bank_c=8,
            bank_lam=0.9,
            roi_queries=5,
            roi_decoder_dim=48,
            device="cpu",
            lr=1e-4,
            wd=0.01,
            warmup=1,
            max_step=10,
        )
        self.s3 = train_s3.build_model(self.data, self.args)
        self.a19 = train_a19.build_model(self.data, self.args)
        self.s3.bank_h.normal_()
        self.s3.bank_ok.fill_(True)
        result = self.a19.load_state_dict(self.s3.state_dict(), strict=False)
        self.assertEqual(set(result.missing_keys), {"bri.weight", "bri.bias"})
        self.inputs = (
            torch.randn(2, 2, 256, 256),
            torch.tensor([[2, 3], [2, 3]]),
            torch.tensor([0, 1]),
        )
        self.idx = torch.tensor([1, 3])

    def test_same_match_and_decode_before_ema(self):
        self.assertIsInstance(self.s3, S3Model)
        self.assertIsInstance(self.a19, A19Model)
        self.assertEqual(
            list(self.s3.trainable_state_dict()),
            [k for k in self.a19.trainable_state_dict() if not k.startswith("bri.")],
        )
        before = self.s3.bank_h.clone()
        for m in (self.s3, self.a19):
            self.assertEqual(set(m(*self.inputs, bank_init=True)), {"bank_cur"})
            self.assertTrue(torch.equal(before, m.bank_h))
        s = self.s3.train()(*self.inputs, bank_idx=self.idx)
        p = self.a19.train()(*self.inputs, bank_idx=self.idx)
        for k in ("roi_query", "roi_profile", "sem_vec", "app_vec", "app", "cond_tokens"):
            torch.testing.assert_close(s[k], p[k], rtol=0, atol=0)
        self.assertTrue(s["roi_query"].requires_grad)
        self.assertFalse(p["roi_query"].requires_grad)
        expected = before.clone()
        expected[self.inputs[2], self.idx] = (
            0.9 * before[self.inputs[2], self.idx] + 0.1 * s["roi_query"].detach()
        )
        torch.testing.assert_close(self.s3.bank_h, expected)
        self.assertTrue(torch.equal(before, self.a19.bank_h))

    def test_optimizer_and_backward_boundaries(self):
        for m in (self.s3, self.a19):
            opt, _ = train.optimizer(m, self.args)
            ids = {id(p) for g in opt.param_groups for p in g["params"]}
            frozen = (
                ("encoders.",)
                if m is self.s3
                else ("encoders.", "frame_emb.", "temporal.", "bank_lin.")
            )
            self.assertEqual(
                ids, {id(p) for k, p in m.named_parameters() if not k.startswith(frozen)}
            )
            out = m.train()(*self.inputs, bank_idx=self.idx)
            (out["cond_tokens"].square().mean() + out["app"].square().mean()).backward()
            for k, p in m.named_parameters():
                if k.startswith(frozen):
                    self.assertIsNone(p.grad, k)
            for layer in (m.sem_in[0], m.app_in[0], m.tok_out[-1]):
                self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
            if m is self.s3:
                self.assertGreater(m.bank_lin[-1].weight.grad.abs().sum().item(), 0)

    def test_checkpoint_restores_stage_and_eval_outputs(self):
        for stage, model in (("s3", self.s3), ("a19", self.a19)):
            ck = dict(
                args={"stage": stage, "arch": "roi_v1"},
                classes=SYN,
                subs=self.data.subjects,
                references=self.data.dataset.keys,
                roi_names=list(ROI_NAMES),
                model=model.trainable_state_dict(),
            )
            restored = from_checkpoint(ck, self.data.encoders)
            self.assertIs(type(restored), type(model))
            with torch.no_grad():
                for key in ("cond_tokens", "roi_profile"):
                    torch.testing.assert_close(
                        model.eval()(*self.inputs)[key],
                        restored.eval()(*self.inputs)[key],
                        rtol=0,
                        atol=0,
                    )


if __name__ == "__main__":
    unittest.main()
