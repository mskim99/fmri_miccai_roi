"""Check final Bank construction, missing pairs, failure isolation and settings."""

from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

import prism
from train import common, train_s3


class ReferenceModel(torch.nn.Module):
    match_in = "roi"
    finetuning = False

    def __init__(self):
        super().__init__()
        self.register_buffer("bank_h", torch.full((2, 18, 6, 3), -17.0))
        self.register_buffer("bank_ok", torch.ones(2, 18, dtype=torch.bool))
        self.scale = torch.nn.Parameter(torch.tensor(2.0))
        self.scans = []

    def forward(self, x, frame_idx, subj, *, bank_init):
        assert bank_init and not self.training and not torch.is_grad_enabled()
        self.scans.extend(zip(subj.tolist(), x.tolist()))
        y = x.float() * self.scale + subj
        return {"bank_cur": y[:, None, None].expand(len(x), 6, 3)}


class FinalBankTests(TestCase):
    def setUp(self):
        self.data = SimpleNamespace(
            root=None,
            split="train",
            subjects=["sub-0001", "sub-0006"],
            keys=list(range(18)),
            items=[(0, i) for i in range(18)] + [(1, 0), (1, 3), (1, 11)],
        )
        self.args = SimpleNamespace(stage="s3", device="cpu", bank_log_every=4)
        self.model = ReferenceModel()

    def test_all_train_pairs_once_no_ema_no_grad(self):
        log = []
        with patch.object(
            common, "load_fmri", side_effect=lambda root, sub, key: torch.tensor(key)
        ):
            common.initialize_bank(self.model, self.data, self.args, log=log.append, final=True)
        self.assertEqual(self.model.scans, self.data.items)
        self.assertEqual(int(self.model.bank_ok.sum()), 21)
        self.assertTrue((self.model.bank_h[~self.model.bank_ok] == 0).all())
        self.assertTrue((self.model.bank_h[1, 11] == 23).all())
        self.assertTrue(any("전체 21/21 (100.0%)" in line for line in log))
        self.assertIsNone(self.model.scale.grad)
        self.assertFalse(self.model.training)

    def test_non_roi_final_pass_keeps_fitted_normalization(self):
        self.model.match_in = "bank"
        self.model.feat_mu = torch.ones(2, 4)
        self.model.feat_sd = torch.full((2, 4), 2.0)
        with patch.object(
            common, "load_fmri", side_effect=lambda root, sub, key: torch.tensor(key)
        ):
            common.initialize_bank(self.model, self.data, self.args, log=lambda _: None, final=True)
        self.assertEqual(self.model.scans, self.data.items)
        self.assertTrue((self.model.feat_mu == 1).all())
        self.assertTrue((self.model.feat_sd == 2).all())

    def test_test_split_rejected_before_loading(self):
        self.data.split = "test"
        with (
            patch.object(common, "load_fmri") as read,
            self.assertRaisesRegex(ValueError, "training split"),
        ):
            common.initialize_bank(self.model, self.data, self.args, final=True)
        read.assert_not_called()

    def test_failed_pass_does_not_publish_partial_checkpoint(self):
        with (
            patch.object(common, "load_fmri", return_value=torch.tensor(float("nan"))),
            patch.object(common, "_save_checkpoint") as publish,
            self.assertRaisesRegex(ValueError, "Non-finite"),
        ):
            train_s3.finalize(self.model, self.data, self.args, 17, publish, lambda s: None)
        publish.assert_not_called()

    def test_removed_command_and_no_accidental_inference(self):
        cfg = prism.Settings()
        parser = prism.build_parser(cfg)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["p10"])
        args = parser.parse_args(["s3"])
        prism.train_settings(args, cfg)
        self.assertFalse(args.infer_after)
        self.assertEqual(cfg.checkpoint, cfg.outputs / "s3/model_final.pt")
        with self.assertRaisesRegex(ValueError, "--infer-after"):
            prism.train_settings(parser.parse_args(["a19", "--infer-after"]), cfg)

    def test_rebuild_has_own_output_and_never_resumes(self):
        cfg = prism.Settings()
        cfg.config.training.stages.s3.resume = True
        args = prism.build_parser(cfg).parse_args(["s3", "--rebuild-bank"])
        prism.train_settings(args, cfg)
        self.assertFalse(args.resume)
        self.assertEqual(args.rebuild_bank, cfg.outputs / "s3/model_final.pt")
        self.assertEqual(args.out_dir, cfg.outputs / "s3/rebuilt")
