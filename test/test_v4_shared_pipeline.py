"""Exercise shared V4 training and subject-specific prediction through the CLI."""

import json
import shutil
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf

import inference
import prism
from test import test_generation_pipeline as integration
from train.run_io import fingerprint
from train.v4_decoder import ROITokenDecoder

SUBJECTS = ["sub-0001", "sub-0006"]
STAGES = ["g33", "v4-encz", "v4", "v4-predict", "v4-predict", "gen", "gen", "a12", "a12"]


def option(job, flag):
    return job[job.index(flag) + 1]


class SharedPipelineTests(unittest.TestCase):
    def setUp(self):
        self.fx = fx = integration.GenerationPipelineTests()
        self.addCleanup(fx.doCleanups)
        fx.setUp()
        self.shared = fx.out / "v4_shared"
        self.options = ["--v4-mode", "shared", "--steps", "2", "--limit", "1"]

    def test_plan_has_one_fit_and_separate_predictions_and_outputs(self):
        self.assertEqual([job[0] for job in self.fx.dry()["jobs"]].count("v4"), 2)
        plan = self.fx.dry(*self.options, "--subs", ",".join(reversed(SUBJECTS)))
        jobs = plan["jobs"]
        self.assertEqual([job[0] for job in jobs], STAGES)
        self.assertEqual(option(jobs[2], "--subs"), ",".join(SUBJECTS))
        self.assertEqual(option(jobs[2], "--v4-mode"), "shared")
        for i, subject in enumerate(SUBJECTS):
            run = self.fx.out / subject / "shared_step_2_n1"
            predict, gen, a12 = jobs[3 + i], jobs[5 + i], jobs[7 + i]
            self.assertEqual(option(predict, "--subject"), subject)
            self.assertEqual(option(predict, "--v4-mode"), "shared")
            self.assertEqual(Path(option(gen, "--ss_ft")), self.shared / "ft_2.pt")
            self.assertEqual(Path(option(gen, "--pred")), run / "pred/tokens")
            self.assertEqual(Path(option(a12, "--glb")), run / "gen/meshes")
        self.assertFalse(self.fx.out.exists())

    def test_yaml_mode_and_standalone_worker_defaults(self):
        def worker(*options):
            stream = StringIO()
            with redirect_stdout(stream):
                prism.main(["--config", str(self.fx.config), "v4", *options, "--dry-run"])
            return json.loads(stream.getvalue())

        self.assertEqual(worker()["subject"], SUBJECTS[0])
        self.fx.y.v4.mode = "shared"
        OmegaConf.save(self.fx.y, self.fx.config)
        self.assertEqual(worker()["shared_subjects"], SUBJECTS)
        self.assertEqual(worker("--v4-mode", "individual")["subject"], SUBJECTS[0])
        self.assertEqual([j[0] for j in self.fx.dry()["jobs"]], STAGES)
        self.assertEqual(
            [j[0] for j in self.fx.dry("--v4-mode", "individual")["jobs"]].count("v4"), 2
        )

    def test_only_distinct_training_subjects_count_toward_shared_fit(self):
        for options in (
            ["--subs", "sub-0001", "--peers", "sub-0006"],
            ["--subs", "sub-0001,sub-0001"],
            ["--subs", "sub-0001,v4_shared"],
            ["--g33-mode", "tokens", "--tokens-root", "/unused"],
        ):
            with (
                self.subTest(options=options),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.fx.dry(*self.options, *options)

    def assert_exports(self):
        root = self.fx.out
        refs = [f"cat/{uid}" for uid in "abcd"]
        hashes = {sub: fingerprint([root / sub / "g33/manifest.json"]) for sub in SUBJECTS}
        for step in (1, 2):
            ckpt = integration.load(self.shared / f"decoder_{step}.pt")
            self.assertEqual(ckpt["format"], "g33-roi-shared-decoder-v1")
            self.assertEqual(ckpt["step"], step)
            self.assertEqual(ckpt["subjects"], SUBJECTS)
            self.assertEqual(ckpt["refs"], refs)
            self.assertEqual(ckpt["g33_hashes"], hashes)
            self.assertEqual(ckpt["ft_hash"], fingerprint([self.shared / f"ft_{step}.pt"]))
        model = ROITokenDecoder(len(refs), width=12, n_subjects=2).eval()
        model.load_state_dict(ckpt["model"])
        for branch in (model.semantic_branch, model.appearance_branch):
            for row in branch.subject_film:
                self.assertTrue(row.detach().any(), "Each subject must receive a training update")
        results = json.loads((root / "last_run_shared.json").read_text())
        self.assertEqual(set(results), set(SUBJECTS))
        for i, sub in enumerate(SUBJECTS):
            run = root / sub / "shared_step_2_n1"
            profile = torch.from_numpy(np.load(root / sub / "g33/test/profiles/y.npy"))
            with torch.inference_mode():
                expected = model(profile[None], torch.tensor([i]))[0].half()
            actual = torch.from_numpy(np.load(run / "pred/tokens/y.npy"))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertFalse((run / "pred/tokens/x.npy").exists())
            self.assertTrue((run / "gen/meshes/y/y.glb").is_file())
            self.assertEqual(Path(results[sub]["meshes"]), run / "a12/external/round_2/meshes")
            self.assertFalse((root / sub / "v4/ft_2.pt").exists())

    def test_fit_once_and_reuse_second_subject_without_retraining(self):
        fx = self.fx
        fx.inputs()
        for uid in "yx":
            suffix = f"npy_data/cat/{uid}.npy"
            shutil.copyfile(fx.data / SUBJECTS[0] / suffix, fx.data / SUBJECTS[1] / suffix)
        # Existing individual training and result files must remain untouched.
        prior = fx.out / SUBJECTS[0] / "v4/state_latest.pt"
        prior.parent.mkdir(parents=True)
        prior.write_bytes(b"individual")
        (fx.out / "last_run.json").write_text("{}")
        calls = []

        def worker(job, cfg, **kwargs):
            stage = job[0]
            calls.append(stage)
            if stage in prism.pipeline.WORKERS:
                return prism.main(["--config", str(cfg.source), *map(str, job), "--device", "cpu"])
            # Only simulate generation and rendering. The pipeline checks the real
            # decoder/flow pairing, token hashes, generation inputs and A12 summary.
            out = option(job, "--out")
            if stage == "gen":
                self.assertEqual(option(job, "--ss_ft"), self.shared / "ft_2.pt")
                meshes = out
            else:
                self.assertEqual(stage, "a12")
                meshes = out / "external/round_2/meshes"
            (meshes / "y").mkdir(parents=True, exist_ok=True)
            (meshes / "y/y.glb").write_bytes(b"mesh")
            if stage == "a12":
                (out / "external/summary.json").write_text('{"rounds":[{"mae":2},{"mae":1}]}')

        models = SimpleNamespace(
            from_pretrained=lambda path: integration.MiniEncoder()
            if "ss_enc_" in path
            else integration.MiniFlow()
        )
        opts = [
            *fx.base,
            *self.options,
            "--atlas-dir",
            str(fx.atlas),
            "--save-every",
            "1",
            "--bs",
            "1",
            "--accum",
            "1",
            "--rank",
            "2",
            "--decoder-width",
            "12",
        ]
        with (
            patch.dict(sys.modules, {"trellis": SimpleNamespace(models=models)}),
            patch.object(inference, "_trellis_class"),
            patch.object(prism, "invoke", side_effect=worker),
            redirect_stdout(StringIO()),
        ):
            prism.main([*opts, "--subs", ",".join(SUBJECTS)])
            self.assertEqual(calls, STAGES)
            self.assert_exports()
            self.assertEqual(prior.read_bytes(), b"individual")
            self.assertEqual((fx.out / "last_run.json").read_text(), "{}")

            # A one-subject request must retain index 1 from the two-subject checkpoint.
            token = fx.out / SUBJECTS[1] / "shared_step_2_n1/pred/tokens/y.npy"
            before = fingerprint([token])
            token.unlink()
            calls.clear()
            predict = [*opts, "--subs", SUBJECTS[1], "--from-stage", "gen", "--to-stage", "gen"]
            prism.main(predict)
            self.assertEqual(calls, ["v4-predict", "gen"])
            self.assertEqual(fingerprint([token]), before)

            (self.shared / "ft_2.pt").write_bytes(b"changed")
            calls.clear()
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                prism.main([*predict, "--resume"])
            self.assertNotIn("gen", calls)
