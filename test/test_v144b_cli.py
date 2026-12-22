"""V14-4B planning and file checks with no model downloads or training data."""

import json
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import evaluate_v4 as ev
import prism
from diagnose_v144b import score_logits
from preprocess import SYN
from test import test_evaluate_v4
from train import pipeline


class V144BPlanningTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.old = self.root / "clip_roi_dino"
        self.new = self.root / "clip_roi_dino_v144b"
        self.config = self.root / "mind3d_pp.yaml"
        self.base = f"paths:\n  outputs: {self.root}\nmethod_cd:\n  out: {self.old}\n  variant: c\n"
        self.config.write_text(self.base)
        self.flags = ["--config", str(self.config)]
        self.variant = ["--variant", "v144b"]

    def options(self, *argv):
        cfg, a = prism._options(self.flags + list(argv))
        return a, prism.configure(cfg, a)

    def test_reuse_without_image_targets_or_flow(self):
        self.config.write_text(
            self.base + "  app_weight: ???\n  flow_weight: ???\nclip:\n  reuse: ???\n"
            "  batch_size: ???\ntrellis: null\nv143:\n  branch_steps: ???\n"
        )
        flags = [*self.variant, "--reuse-g33", str(self.old)]
        for name in ("v4", pipeline.CHAIN):
            cmd = [name, *flags] + (["--to-stage", "v4"] if name == pipeline.CHAIN else [])
            a, plan = self.options(*cmd)
            self.assertEqual(plan, ["g33", "dino", "v4"])
            self.assertFalse(pipeline.needs_trellis(a, plan))
            self.assertTrue(a.dino_read_only)
            if name == "v4":
                self.assertTrue(a.train_only)
            self.assertEqual(a.out, self.new)
            self.assertEqual(a.bank_dir, self.new / "roi_bank")
            self.assertEqual((a.steps, a.clip_rank), (4000, 8))
            self.assertEqual((a.sem_weight, a.logit_scale), (0.1, 10.0))
            self.assertEqual((a.clip_model, a.clip_pretrained), ("ViT-H-14", "laion2b_s32b_b79k"))
            for key in ("app_weight", "clip_bs", "reuse_clip", "flow_weight", "branch_steps"):
                self.assertIsNone(getattr(a, key, None))
            restored = pipeline._restore_args(json.loads(json.dumps(vars(a), default=str)))
            self.assertEqual(restored.reuse_g33, self.old)
            self.assertEqual(restored.clip_rank, 8)
            with redirect_stdout(StringIO()) as log:
                prism.main(["--dry-run", *self.flags, *cmd])
            self.assertIn("V14-4B | joint training", log.getvalue())
            self.assertIn("32,000 samples/subject", log.getvalue())
            self.assertFalse(self.old.exists())
            self.assertFalse(self.new.exists())

    def test_yaml_defaults_and_cli_overrides(self):
        self.config.write_text(
            self.base.replace("variant: c", "variant: v144b")
            + f"v144b:\n  out: {self.root}/experiment\n  clip_rank: 2\n"
            + "clip:\n  pretrained: ~/weights/clip.pt\n"
        )
        a, plan = self.options("v4", "--steps", "1")
        self.assertEqual(plan, ["dino", "v4"])
        self.assertEqual(a.clip_rank, 2)
        self.assertEqual(a.out, self.root / "experiment")
        self.assertEqual(a.clip_pretrained, str(Path.home() / "weights/clip.pt"))
        a, _ = self.options(
            "v4", "--clip-rank", "4", "--out", str(self.new), "--clip-pretrained", "tag"
        )
        self.assertEqual((a.out, a.clip_rank, a.clip_pretrained), (self.new, 4, "tag"))
        self.assertEqual(self.options("v4", "--variant", "c")[0].out, self.old)
        self.assertEqual(
            self.options("v4", "--variant", "v143")[0].out, self.root / "clip_roi_dino_v143"
        )
        self.config.write_text(self.base + "v144b:\n  out: null\n")
        self.assertEqual(self.options("v4", *self.variant)[0].out, self.new)

    def test_single_stage_and_active_objectives(self):
        for options in (
            ["--branch-steps", "1"],
            ["--geometry-steps", "1"],
            ["--decoder-rank", "4"],
            ["--app-weight", "0"],
            ["--reuse-clip", "old.pt"],
            ["--clip-bs", "16"],
            ["--flow-weight", "0.1"],
            ["--rank", "8"],
            ["--zgt", "zgt"],
            ["--sem-weight", "0"],
            ["--logit-scale", "0"],
            ["--clip-rank", "0"],
            ["--global-weight", "0", "--residual-weight", "0"],
            ["--dino-weight", "0"],
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.options("v4", *self.variant, *options)
        with self.assertRaisesRegex(ValueError, "text prototypes"):
            self.options("clip", *self.variant)

    def test_semantic_top1_matches_uids_and_class_order(self):
        keys = [SYN[1] + "/z", SYN[0] + "/a", SYN[4] + "/c"]
        path = self.root / "analysis.npz"
        logits = np.eye(len(SYN))[[1, 0, 2]]
        np.savez(path, uids=["z", "a", "c"], classes=SYN, logits=logits)
        self.assertEqual(score_logits(path, keys), 2)
        with self.assertRaises(ValueError):
            score_logits(path, keys[::-1])
        np.savez(path, uids=["z", "a", "c"], classes=SYN[::-1], logits=logits)
        with self.assertRaises(ValueError):
            score_logits(path, keys)
        logits[2, 0] = np.nan
        np.savez(path, uids=["z", "a", "c"], classes=SYN, logits=logits)
        with self.assertRaises(ValueError):
            score_logits(path, keys)

    def test_prediction_generation_and_legacy_training(self):
        self.config.write_text(self.base + "clip: null\nv144b:\n  clip_rank: ???\n")
        flags = [*self.variant, "--steps", "500"]
        a, plan = self.options(pipeline.CHAIN, "--from-stage", "gen", *flags)
        self.assertEqual(plan, ["v4-predict", "gen", "a12"])
        self.assertEqual(pipeline.run_dir(a, a.subs[0]), self.new / "sub-0001/v144b_step_500")
        self.assertEqual(self.options("v4-predict", *flags)[1], ["v4-predict"])
        self.assertEqual(
            self.options("v4-predict", *flags, "--reuse-g33", str(self.old))[1],
            ["g33", "v4-predict"],
        )
        self.assertEqual(self.options("gen", *flags)[1], ["gen"])
        self.assertEqual(self.options("a12", *flags)[1], ["a12"])
        for stage in ("v4-predict", "gen", "a12"):
            a, plan = self.options(stage, "--mode", "v144b", "--steps", "500")
            self.assertEqual(plan, [stage])
            self.assertEqual(pipeline.run_dir(a, a.subs[0]), self.new / "sub-0001/v144b_step_500")
        self.assertEqual(self.options("v4", "--variant", "c")[1], ["clip", "dino", "v4"])
        self.assertEqual(self.options("v4", "--variant", "v143")[1], ["clip", "dino", "v4"])
        self.assertEqual(self.options("v4", "--variant", "c2")[1], ["dino", "v4"])

    def test_standalone_evaluator_on_generated_files(self):
        fixture = test_evaluate_v4.StandaloneEvalTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.fixture("v144b")
        self.config.write_text(
            f"paths:\n  data: {fixture.data}\n  gt_mesh: {fixture.root}/gt_mesh\n"
            f"  gt_views: {fixture.root}/gt_views\nmethod_cd:\n  out: {self.old}\n"
            f"v144b:\n  out: {fixture.root}\n"
        )
        argv = [
            "evaluate_v4.py",
            *self.flags,
            "--mode",
            "v144b",
            "--steps",
            "9",
            "--subs",
            fixture.sub,
            "--drop-roi",
            "V2",
            "--stage",
            "both",
            "--check-files",
        ]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
            ev.main()
        (report,) = (fixture.root / "evaluation_v4").glob("v144b_step_9_drop_V2_check_*")
        data = ev.read_json(report / "protocol.json")
        self.assertEqual(data["mode"], "v144b")
        self.assertEqual(data["training"][fixture.sub]["seen"], "72")
        self.assertEqual(data["training"][fixture.sub]["directory"], str(fixture.root / "v144b"))
        self.assertFalse(self.old.exists())
