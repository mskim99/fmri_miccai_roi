"""CLI migration, cache boundaries and no-training paths."""

import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import prism
from evaluate_v4 import generation_metadata, run_path
from train import pipeline
from train.g33_bank import _import_bank
from train.roi_masks import ROI_NAMES
from train.run_io import fingerprint, write_report


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.cfg = self.base / "server.yaml"
        self.old = self.base / "v11"
        self.cfg.write_text(f"""paths:
  workspace: {self.base.as_posix()}
  data: {self.base.as_posix()}
  encoder: /weights/ukb.pt
v4:
  out: {self.old.as_posix()}
  subjects: [sub-0001, sub-0006, sub-0007]
  bs: 4
  hold: 0.1
  save_every: 2000
  rank: 64
g33:
  encoder: /weights/sub{{number}}_encoder.pt
  atlas_dir: {self.base.as_posix()}/atlas
""")
        self.old.mkdir()
        (self.old / "untouched").write_text("baseline")
        ann = self.base / "annotations"
        ann.mkdir()
        (ann / "core_train_list.txt").write_text("syn/b\nsyn/a\nsyn/c\n")
        (ann / "core_test_list.txt").write_text("syn/t\nsyn/u\n")
        self.command = ["--config", str(self.cfg)]

    def args(self, *argv):
        cfg, a = prism._options(self.command + list(argv))
        return a, prism.configure(cfg, a)

    def test_migration_and_paths(self):
        a, plan = self.args(pipeline.CHAIN, "--to-stage", "v4")
        self.assertEqual(plan, ["g33", "clip", "dino", "shapes", "v4"])
        self.assertEqual(a.out, self.base / "outputs/roi_prism_v14")
        self.assertEqual(a.hold, 0.1)
        self.assertEqual(a.bs * a.accum * a.steps // len(a.subs), 32000)
        self.assertEqual(a.save_every, 500)
        self.assertEqual(a.encoders["sub-0006"].name, "sub06_encoder.pt")
        self.assertEqual(a.atlas_dir, self.base / "atlas")
        self.assertIsNone(a.roi_masks)
        self.assertEqual((a.variant, a.rank, a.bs, a.accum), ("cd", 64, 3, 8))
        a2 = pipeline._restore_args(json.loads(json.dumps(vars(a), default=str)))
        self.assertEqual(a2.encoders, a.encoders)
        self.assertEqual(a2.bank_dir, a.bank_dir)
        with self.assertRaisesRegex(ValueError, "v11/v12 output"):
            self.args(pipeline.CHAIN, "--out", str(self.old))
        with redirect_stdout(StringIO()) as buf:
            prism.main(["--dry-run", *self.command, pipeline.CHAIN, "--to-stage", "v4"])
        self.assertIn("32,000 samples/subject", buf.getvalue())
        self.assertFalse(a.out.exists())
        self.assertEqual((self.old / "untouched").read_text(), "baseline")

    def test_v12_config_and_readonly_reuse(self):
        self.cfg.write_text(f"""paths:
  workspace: {self.base}
method_a:
  out: {self.old}
  subjects: [sub-0007, sub-0006, sub-0001]
  steps: 4000
  sem_weight: 1.0
  bs: 12
  accum: 2
method_cd:
  app_weight: 0.2
trellis:
  python: /environment/bin/python
""")
        a, plan = self.args(pipeline.CHAIN, "--reuse-v12", str(self.old), "--gpu", "1")
        self.assertEqual((a.sem_weight, a.app_weight), (0.1, 0.2))
        self.assertEqual(a.bs * a.accum, 24)
        self.assertEqual(a.reuse_bank, self.old / "roi_bank")
        self.assertEqual(a.reuse_clip, self.old / "clip/targets.pt")
        self.assertEqual(a.out, self.base / "outputs/roi_prism_v14")
        self.assertEqual(plan, ["g33", "clip", "dino", "shapes", "v4", "v4-predict", "gen", "a12"])
        b = pipeline._restore_args(json.loads(json.dumps(vars(a), default=str)))
        for key in ("reuse_clip", "reuse_bank", "voxels", "gt_mesh"):
            self.assertEqual(getattr(a, key), getattr(b, key))
        with self.assertRaisesRegex(ValueError, "v11/v12"):
            self.args("v4", "--out", str(self.old))
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "5,7"}):
            for stage in ("shapes", "v4"):
                python, env = pipeline._worker_env(a, stage)
                self.assertEqual(str(python), "/environment/bin/python")
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "7")
            with patch("train.v4_train.train") as train:
                pipeline._worker("v4", b)
                self.assertEqual(train.call_args.args[0].device, "cuda:0")
            c, plan = self.args("v4", "--variant", "c")
            self.assertEqual(plan, ["clip", "dino", "v4"])
            self.assertFalse(pipeline._external(c, "v4"))
        self.assertFalse(a.out.exists())

    def test_c2_reuse_no_clip_or_flow_and_independent_generation(self):
        self.cfg.write_text(
            self.cfg.read_text()
            + """
clip: null
method_cd:
  variant: c2
  sem_weight: -1
  app_weight: -1
  logit_scale: -1
  rank: 0
"""
        )
        a, plan = self.args(pipeline.CHAIN, "--reuse-v12", str(self.old))
        self.assertEqual(plan, ["g33", "dino", "v4", "v4-predict", "gen", "a12"])
        self.assertIsNone(a.reuse_clip)
        self.assertEqual(a.reuse_bank, self.old / "roi_bank")
        self.assertFalse(pipeline._external(a, "v4"))
        self.assertEqual(pipeline.run_dir(a, a.subs[0]).name, "c2_step_4000")
        self.assertEqual(self.args("v4")[1], ["dino", "v4"])
        self.assertEqual(
            self.args(pipeline.CHAIN, "--from-stage", "gen")[1], ["v4-predict", "gen", "a12"]
        )
        with redirect_stdout(StringIO()) as text:
            prism.main(
                [
                    "--dry-run",
                    *self.command,
                    pipeline.CHAIN,
                    "--variant",
                    "c2",
                    "--to-stage",
                    "v4",
                    "--bs",
                    "12",
                    "--accum",
                    "2",
                ]
            )
        for line in ("g33 → dino → v4", "32,000 samples/subject", "V4 C2"):
            self.assertIn(line, text.getvalue())
        for label in ("CLIP", "Shapes", "TRELLIS"):
            self.assertNotIn(label, text.getvalue())
        self.assertFalse(a.out.exists())

    def test_c2_training_ignores_unconfigured_auxiliary_stages(self):
        self.cfg.write_text(
            self.cfg.read_text()
            + """
trellis: null
clip:
  reuse: ???
method_cd:
  sem_weight: ???
  rank: ???
  zgt: ???
  voxels: ???
  flow_lr: ???
"""
        )
        a, plan = self.args(pipeline.CHAIN, "--variant", "c2", "--to-stage", "v4")
        self.assertEqual(plan, ["g33", "dino", "v4"])
        self.assertFalse(pipeline.needs_trellis(a, plan))
        self.assertIsNone(a.reuse_clip)
        self.assertIsNone(a.zgt)

    def test_c2_requires_active_finite_dino_terms(self):
        for changes in [
            ["--dino-weight", "0"],
            ["--global-weight", "0", "--residual-weight", "0"],
            ["--residual-weight", "nan"],
            ["--global-weight", "-0.1"],
        ]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "weights"):
                self.args("v4", "--variant", "c2", *changes)

    def test_invalid_settings_fail_before_loading_teachers(self):
        for flag, value in [
            ("--rank", "0"),
            ("--flow-weight", "0"),
            ("--tok-noise", "-1"),
            ("--p-uncond", "1.7"),
            ("--residual-weight", "nan"),
            ("--flow-lr", "0"),
        ]:
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                self.args("v4", flag, value)
        self.assertEqual(self.args("shapes")[1], ["shapes"])
        a, plan = self.args(pipeline.CHAIN, "--variant", "c", "--to-stage", "v4")
        self.assertEqual(plan, ["g33", "clip", "dino", "v4"])
        self.assertEqual(pipeline.run_dir(a, a.subs[0]).name, "c_step_4000")
        with self.assertRaisesRegex(ValueError, "same CUDA"):
            self.args("v4", "--device", "cuda:1", "--gpu", "0")

    def test_generation_never_schedules_fitting(self):
        a, plan = self.args(
            pipeline.CHAIN,
            "--from-stage",
            "gen",
            "--subs",
            "sub-0006",
            "--steps",
            "500",
            "--drop-roi",
            "v2",
        )
        self.assertEqual(plan, ["v4-predict", "gen", "a12"])
        self.assertEqual(
            pipeline.run_dir(a, a.subs[0]), run_path(a.out, "sub-0006", "cd", 500, "V2")
        )
        self.assertEqual(self.args("gen")[1], ["gen"])
        self.assertEqual(self.args("v4-predict")[1], ["v4-predict"])
        with self.assertRaisesRegex(ValueError, "must precede"):
            self.args(pipeline.CHAIN, "--from-stage", "a12", "--to-stage", "g33")
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,5"}):
            a.gpu = 1
            self.assertEqual(pipeline._worker_env(a, "gen")[1]["CUDA_VISIBLE_DEVICES"], "5")
            self.assertEqual(
                pipeline._worker_env(a, "v4-predict")[1]["CUDA_VISIBLE_DEVICES"], "3,5"
            )

    def test_copy_compatible_bank_and_reject_stale_inputs(self):
        src = self.old / "roi_bank"
        dst = self.base / "roi_bank"
        dst.mkdir()
        subjects = ["sub-0001"]
        refs = ["syn/a", "syn/b", "syn/c"]
        meta = dict(subjects=subjects, refs=refs, hold=0.0)
        write_report(src / "manifest.json", meta)
        x = torch.randn(1, 3, 6, 16)
        torch.save(
            dict(
                subjects=subjects,
                refs=refs,
                roi_names=list(ROI_NAMES),
                roi_masks=torch.eye(6, 256)[None],
                bank_ok=torch.ones(1, 3, dtype=torch.bool),
                bank_h=torch.nn.functional.normalize(x - x.mean(-1, keepdim=True), dim=-1),
            ),
            src / "bank.pt",
        )
        digest = fingerprint([src / "bank.pt"])
        write_report(src / "ready.json", dict(bank=digest))
        with self.assertRaisesRegex(ValueError, "inputs differ"):
            _import_bank(src, dst, dict(meta, hold=0.2))
        self.assertFalse((dst / "bank.pt").exists())
        _import_bank(src, dst, meta)
        self.assertEqual(fingerprint([dst / "bank.pt"]), digest)
        self.assertFalse((dst / "bank.pt").samefile(src / "bank.pt"))

    def test_dino_scope_and_preprocessing_guard(self):
        a, plan = self.args("dino")
        self.assertEqual(plan, ["dino"])
        for u in ("a", "b", "c"):
            path = a.frames / u / "0.png"
            path.parent.mkdir(parents=True)
            path.touch()
        with patch("inference.run_dinov2") as extract:
            extract.side_effect = lambda opt: self.assertEqual(
                opt.uid_list.read_text().splitlines(), ["b", "a", "c"]
            )
            pipeline._dino(a)
        extract.assert_called_once()
        a.view = 2
        with self.assertRaisesRegex(ValueError, "preprocessing changed"):
            pipeline._dino(a)

    def test_v14_reuse_skips_raw_input_configuration(self):
        fresh = self.base / "v14"
        source = self.base / "v13"
        args = ["--reuse-g33", str(source), "--out", str(fresh), "--variant", "c"]
        a, plan = self.args(pipeline.CHAIN, "--to-stage", "v4", *args)
        self.assertEqual(plan, ["g33", "clip", "dino", "v4"])
        self.assertTrue(a.dino_read_only)
        self.assertFalse(hasattr(a, "encoders"))
        self.assertEqual(a.decoder_width, 256)
        self.assertEqual(a.out, fresh)
        restored = pipeline._restore_args(json.loads(json.dumps(vars(a), default=str)))
        with patch("train.g33_bank.reuse_g33") as reuse, patch("train.g33_bank.run_g33") as build:
            pipeline._worker("g33", restored)
            reuse.assert_called_once_with(restored, source)
            build.assert_not_called()
        b, plan = self.args("v4", *args)
        self.assertTrue(b.train_only)
        self.assertEqual(plan[0], "g33")
        with self.assertRaisesRegex(ValueError, "separate"):
            self.args("g33", "--reuse-g33", str(fresh), "--out", str(fresh))
        with self.assertRaisesRegex(ValueError, "only one"):
            self.args(pipeline.CHAIN, *args, "--reuse-bank", str(self.base / "roi_bank"))
        self.assertFalse(fresh.exists())

    def test_v14_yaml_reuse_and_no_training_on_generation(self):
        self.cfg.write_text(self.cfg.read_text() + f"  reuse_g33: {self.base}/cache\n")
        a, plan = self.args(pipeline.CHAIN, "--from-stage", "gen")
        self.assertEqual(plan, ["v4-predict", "gen", "a12"])
        a, plan = self.args(
            pipeline.CHAIN, "--from-stage", "gen", "--reuse-g33", str(self.base / "cache")
        )
        self.assertEqual(plan, ["g33", "v4-predict", "gen", "a12"])
        a, plan = self.args(pipeline.CHAIN, "--to-stage", "v4", "--decoder-width", "128")
        self.assertEqual(a.reuse_g33, self.base / "cache")
        self.assertEqual(a.decoder_width, 128)
        self.assertTrue(a.dino_read_only)

    def test_generation_contract(self):
        a, _ = self.args("gen", "--steps", "3", "--subs", "sub-0006")
        s = a.subs[0]
        run = pipeline.run_dir(a, s)
        pred = run / "pred"
        tokens = pred / "tokens"
        tokens.mkdir(parents=True)
        for uid in ["t", "u"]:
            np.save(tokens / f"{uid}.npy", np.zeros((1, 1)))
        ckpt = a.out / "cd/decoder_3.pt"
        ckpt.parent.mkdir()
        ckpt.write_bytes(b"fixture")
        uids = ["t", "u"]
        write_report(
            pred / "manifest.json",
            dict(
                subject=s,
                step=3,
                v4_mode="cd",
                decoder_format="roi-prism-v14-v1",
                uids=uids,
                decoder=fingerprint([ckpt]),
                run=run.name,
                drop_roi=None,
            ),
        )
        (pred / "analysis.npz").write_bytes(b"fixture")
        write_report(
            pred / "ready.json",
            dict(
                manifest=fingerprint([pred / "manifest.json"]),
                analysis=fingerprint([pred / "analysis.npz"]),
                tokens={u: fingerprint([tokens / f"{u}.npy"]) for u in uids},
            ),
        )
        with patch("inference.generate_base") as fake:
            pipeline._generate(a)
            self.assertEqual(fake.call_args.args[0].seed, 42)
            self.assertEqual(fake.call_args.args[0].weights, ckpt)
            self.assertEqual(fake.call_args.args[0].variant, "cd")
            self.assertEqual(fake.call_args.args[0].pred, tokens)
        meta = generation_metadata(run, s, "cd", 3, uids)
        self.assertEqual(meta["seed"], 42)
        self.assertEqual((run / "gen/uids.txt").read_text().splitlines(), uids)
        (tokens / "u.npy").write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "Inconsistent V4 export"):
            pipeline._generate(a)
