"""CLI-to-CLI offline checks. TRELLIS, CUDA rendering and the GPU are simulated."""

import json
import sys
import unittest
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

import inference
import prism
from train.model import fMRI_Encoder
from train.run_io import fingerprint
from train.v4_decoder import ROITokenDecoder
from test.test_v4_train import TinyFlow, load


class MiniFlow(TinyFlow):
    def forward(self, x, times, cond):
        return super().forward(x, times, cond[..., :2])


class MiniEncoder(torch.nn.Module):
    def forward(self, grid, sample_posterior):
        assert sample_posterior is False
        return grid[:, :, ::4, ::4, ::4].expand(-1, 8, -1, -1, -1)


class GenerationPipelineTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = root = Path(folder.name)
        self.config = root / "mind3d_roi.yaml"
        self.y = y = OmegaConf.load(prism.ROOT / "mind3d_pp.yaml")
        y.paths.workspace = str(root)
        y.paths.encoder = str(root / "frozen.pt")
        y.v4.subjects = ["sub-0001", "sub-0006"]
        del y.training
        del y.paths.checkpoint
        y.trellis.limit = 1
        y.trellis.gen_names = "must_not_read"
        y.trellis.txt_ft = "must_not_apply"
        y.trellis.app_seed = 1234
        enc = y.model.params.fmri_encoder_config
        enc.embed_dim, enc.num_heads, enc.encoder_depth = 16, 2, 1
        self.data = Path(y.paths.data)
        self.out = Path(y.v4.out)
        self.base = ["--config", str(self.config), "g33-v4-a12"]
        OmegaConf.save(y, self.config)

    def dry(self, *args):
        stream = StringIO()
        with redirect_stdout(stream):
            prism.main([*self.base, *args, "--dry-run"])
        return json.loads(stream.getvalue())

    def test_old_yaml_two_subjects_and_shared_targets(self):
        self.y.paths.checkpoint = "${missing.ignored}"
        self.y.training = {"subjects": ["unrelated"], "stages": None, "roi_masks": "already-fitted"}
        self.y.v4.subjects = "${training.subjects}"
        self.y.v4.out = "${paths.outputs}/g33_v4_a12"
        del self.y.g33
        OmegaConf.save(self.y, self.config)
        result = self.dry(
            "--subs",
            "sub-0001,sub-0006",
            "--steps",
            "17",
            "--gpu",
            "1",
            "--slat-text",
            "{subject}/text.json",
        )
        jobs = result["jobs"]
        self.assertEqual(
            [j[0] for j in jobs],
            ["g33", "v4-encz", "v4", "v4", "v4-predict", "v4-predict", "gen", "gen", "a12", "a12"],
        )
        self.assertIn("sub-0001,sub-0006", jobs[0])
        self.assertIn("already-fitted", jobs[0])
        self.assertEqual(result["source"], "roi")
        self.assertNotIn("ckpt", result)
        self.assertNotIn("--ckpt", str(jobs))
        self.assertNotIn("unrelated", str(jobs))
        self.assertEqual(result["out"], str(self.out))
        cfg = prism.Settings(self.config, independent=True)
        parser = prism.build_parser(cfg)
        for sub, job in zip(["sub-0001", "sub-0006"], jobs[6:8]):
            parsed = parser.parse_args(list(map(str, job)))
            prism.trellis_settings(parsed, cfg, check_files=False)
            self.assertEqual(parsed.ss_ft, self.out / sub / "v4/ft_17.pt")
            self.assertEqual(parsed.pred, self.out / sub / "step_17/pred/tokens")
            self.assertEqual(parsed.slat_text, Path(sub) / "text.json")
            self.assertIsNone(parsed.txt_ft)
            self.assertIsNone(parsed.app_seed)
            self.assertEqual(parsed.limit, 0)
        self.assertFalse(self.out.exists())

    def test_roi_mode_ignores_obsolete_token_sources_and_orders_peers(self):
        self.y.g33.model = "/unused/older_model.ts"
        self.y.g33.tokens_root = "/unused/tokens"
        OmegaConf.save(self.y, self.config)
        for stage in ("g33", "v4", "gen"):
            plan = self.dry(
                "--from-stage", stage, "--subs", "sub-0006", "--peers", "sub-0007,sub-0001"
            )
            self.assertEqual(plan["source"], "roi")
            self.assertIn("v4-predict", plan["stages"])
            self.assertNotIn("unused", str(plan["jobs"]))
            if stage == "g33":
                self.assertEqual(plan["peers"], ["sub-0001", "sub-0006", "sub-0007"])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.dry("--g33-mode", "roi", "--tokens-root", "/unused")

    def test_subsets_external_latents_and_invalid_options(self):
        plan = self.dry("--z", "already_done", "--from-stage", "v4", "--to-stage", "gen")
        self.assertEqual(plan["stages"], ["v4", "v4-predict", "gen"])
        self.assertIn("already_done", plan["jobs"][0])
        for options in (
            ["--subs", "a,a"],
            ["--subs", "../b"],
            ["--rank", "0"],
            ["--from-stage", "a12", "--to-stage", "gen"],
            ["--limit", "-1"],
        ):
            with (
                self.subTest(options=options),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                self.dry(*options)

    def annotations(self):
        ann = self.data / "annotations"
        ann.mkdir(parents=True)
        (ann / "core_train_list.txt").write_text("cat/a\ncat/b\ncat/c\ncat/d\n")
        (ann / "core_test_list.txt").write_text("cat/y\ncat/x\n")

    def test_overlap_missing_gt_or_failed_stage_blocks_following_commands(self):
        self.annotations()
        with (
            patch.object(prism, "invoke") as worker,
            redirect_stderr(StringIO()),
            redirect_stdout(StringIO()),
        ):
            with self.assertRaises(SystemExit):
                prism.main(self.base)
            worker.assert_not_called()
            worker.side_effect = SystemExit(19)
            with self.assertRaises(SystemExit) as exc:
                prism.main([*self.base, "--to-stage", "gen"])
            self.assertEqual(exc.exception.code, 19)
            worker.assert_called_once()
            (self.data / "annotations/core_test_list.txt").write_text("other/a\n")
            with self.assertRaises(SystemExit):
                prism.main([*self.base, "--to-stage", "v4"])
            worker.assert_called_once()

    def inputs(self):
        self.annotations()
        torch.manual_seed(33)
        enc = fMRI_Encoder(self.y.model.params.fmri_encoder_config)
        torch.save(enc.state_dict(), self.y.paths.encoder)
        self.atlas = self.root / "atlas"
        self.atlas.mkdir()
        # Only the target subject has test scans. No test images or latents exist.
        for index, (sub, uids) in enumerate((("sub-0001", "abcdyx"), ("sub-0006", "abcd"))):
            atlas = np.eye(6, dtype=np.float32)[(np.arange(256) + index) % 6].T
            np.savez(self.atlas / f"{sub}.npz", subject=sub, atlas=atlas)
            fmri = self.data / sub / "npy_data/cat"
            fmri.mkdir(parents=True)
            for uid in uids:
                np.save(fmri / f"{uid}.npy", torch.randn(8, 256, 256).numpy())
        dino = Path(self.y.paths.targets) / "dino"
        dino.mkdir(parents=True)
        voxels = Path(self.y.paths.targets) / "voxels"
        voxels.mkdir(parents=True)
        for uid in "abcd":
            np.save(dino / f"{uid}.npy", torch.randn(1374, 1024).half().numpy())
            frame = Path(self.y.paths.gt_views) / uid / "0.png"
            frame.parent.mkdir(parents=True)
            Image.new("RGB", (3, 3), (100, 100, 100)).save(frame)
            np.save(voxels / f"{uid}.npy", np.full(32768, 255, np.uint8))

    def assert_roi_artifacts(self):
        sub = self.out / "sub-0001"
        bank = load(self.out / "roi_bank/bank.pt")
        refs = [f"cat/{uid}" for uid in "abcd"]
        self.assertEqual(bank["subjects"], ["sub-0001", "sub-0006"])
        self.assertEqual(bank["refs"], refs)
        self.assertEqual(bank["bank_h"].shape, (2, 4, 6, 16))
        self.assertEqual(bank["roi_masks"].shape, (2, 6, 256))
        self.assertTrue(bank["bank_ok"].all())
        self.assertFalse((self.out / "sub-0006/v4").exists())
        for split, uids in (("train", "abcd"), ("test", "yx")):
            for col, uid in enumerate(uids):
                root = sub / "g33" / split
                profile = np.load(root / f"profiles/{uid}.npy")
                weights = np.load(root / f"weights/{uid}.npy")
                for array in (profile, weights):
                    self.assertEqual(array.shape, (6, 4))
                    self.assertTrue(np.isfinite(array).all())
                    if split == "train":
                        self.assertFalse(array[:, col].any())
                self.assertTrue((weights >= 0).all())
                np.testing.assert_allclose(weights.sum(1), 1.0, atol=1e-6)
        for step in (1, 2):
            checkpoint = load(sub / f"v4/decoder_{step}.pt")
            self.assertEqual(checkpoint["step"], step)
            self.assertEqual(checkpoint["refs"], refs)
            self.assertEqual(checkpoint["subject"], sub.name)
            self.assertEqual(checkpoint["width"], 12)
            self.assertEqual(checkpoint["g33_hash"], fingerprint([sub / "g33/manifest.json"]))
            self.assertEqual(checkpoint["ft_hash"], fingerprint([sub / f"v4/ft_{step}.pt"]))
        model = ROITokenDecoder(len(refs), width=12).eval().requires_grad_(False)
        model.load_state_dict(checkpoint["model"])
        query = torch.from_numpy(np.stack([np.load(sub / "g33/test/profiles/y.npy")]))
        with torch.inference_mode():
            expected = model(query)[0].half()
        tokens = sub / "step_2_n1/pred/tokens"
        actual = torch.from_numpy(np.load(tokens / "y.npy"))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertFalse((tokens / "x.npy").exists())

    def test_standalone_fmri_through_v4_gen_and_a12(self):
        self.inputs()
        invoked = []

        def worker(job, cfg, *, gpu=False, gpu_id=None):
            invoked.append(job[0])
            self.assertEqual(gpu, job[0] in ("v4-encz", "v4", "gen"))
            self.assertEqual(gpu_id, None if job[0] == "a12" else 0)
            device = ["--device", "cpu"] if job[0] in prism.pipeline.WORKERS else []
            prism.main(["--config", str(cfg.source), *map(str, job), *device])

        def render(args, cfg, meshes, output, views):
            self.assertEqual(args.gpu, 0)
            value = {"round_0": 50, "round_1": 80, "round_2": 99}[output.parent.name]
            (output / "y").mkdir(parents=True, exist_ok=True)
            Image.new("RGBA", (2, 2), (value, value, value, 255)).save(output / "y/0.png")

        def export(target):
            mat = {"pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.2, 0.2, 1.0]}}
            doc = {"asset": {"version": "2.0"}, "materials": [mat], "buffers": [{"byteLength": 4}]}
            Path(target).write_bytes(inference._glb_bytes(doc, bytearray(4)))

        def get_tokens(path):
            self.assertEqual(path, self.out / "sub-0001/step_2_n1/pred/tokens/y.npy")
            tokens = torch.from_numpy(np.load(path))
            self.assertEqual(tuple(tokens.shape), (1374, 1024))
            self.assertEqual(tokens.dtype, torch.float16)
            return tokens.float()[None]

        fake_models = SimpleNamespace(
            from_pretrained=lambda path: MiniEncoder() if "ss_enc_" in path else MiniFlow()
        )
        utils = SimpleNamespace(
            postprocessing_utils=SimpleNamespace(
                to_glb=lambda *a, **kw: SimpleNamespace(export=export)
            )
        )
        pipe = SimpleNamespace(models={"sparse_structure_flow_model": MiniFlow()})
        fake = {"trellis": SimpleNamespace(models=fake_models), "trellis.utils": utils}
        opts = [
            *self.base,
            "--subs",
            "sub-0001",
            "--peers",
            "sub-0006",
            "--atlas-dir",
            str(self.atlas),
            "--decoder-width",
            "12",
            "--steps",
            "2",
            "--save-every",
            "1",
            "--bs",
            "1",
            "--accum",
            "1",
            "--rank",
            "2",
            "--limit",
            "1",
        ]
        with (
            patch.dict(
                sys.modules,
                {**fake, "train.train_s3": None, "train.model_s3": None, "train.roi_model": None},
            ),
            patch("train.model.build_from_ckpt", side_effect=AssertionError("unrelated decoder")),
            patch.object(prism, "invoke", side_effect=worker),
            patch.object(prism, "render_job", side_effect=render),
            patch.object(inference, "_trellis_class"),
            patch.object(inference, "load_pipeline", return_value=pipe),
            patch.object(inference, "get_tokens", side_effect=get_tokens),
            patch.object(
                inference, "sample_mesh", return_value=({"gaussian": [0], "mesh": [0]}, None)
            ) as sampler,
            redirect_stdout(StringIO()),
        ):
            prism.main(opts)
            self.assertEqual(invoked, ["g33", "v4-encz", "v4", "v4-predict", "gen", "a12"])
            self.assert_roi_artifacts()
            self.assertFalse((self.out.parent / "s3").exists())
            self.assertFalse((self.out.parent / "p10").exists())
            self.assertFalse((self.out / "zgt/x.npy").exists())
            self.assertFalse((self.out / "zgt/y.npy").exists())
            result = json.loads((self.out / "last_run.json").read_text())["sub-0001"]
            self.assertEqual(
                json.loads(Path(result["summary"]).read_text())["rounds"][-1]["mae"], 1
            )
            raw = self.out / "sub-0001/step_2_n1/gen/meshes/y/y.glb"
            self.assertAlmostEqual(inference.tex_p99(raw), 0.2)
            self.assertAlmostEqual(inference.tex_p99(Path(result["meshes"]) / "y/y.glb"), 0.5)
            self.assertFalse((raw.parents[1] / "x/x.glb").exists())
            # A resumed run reuses the matched outputs, but cannot silently reuse a changed ft.
            prism.main([*opts, "--resume"])
            sampler.assert_called_once()
            # Inference only needs cached profiles and paired exports, and repairs a
            # modified token even when it still has a valid shape and dtype.
            Path(self.y.paths.encoder).unlink()
            self.atlas.rename(self.root / "no_atlas_now")
            (Path(self.y.paths.targets) / "dino").rename(self.root / "no_dino_now")
            (self.data / "sub-0001").rename(self.root / "no_fmri_now")
            pred = self.out / "sub-0001/step_2_n1/pred"
            token = pred / "tokens/y.npy"
            before = fingerprint([token])
            np.save(token, np.zeros((1374, 1024), dtype=np.float16))
            from train.v4_predict import verify_predictions

            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                verify_predictions(pred, self.out / "sub-0001/v4/ft_2.pt", ["y"])
            invoked.clear()
            prism.main([*opts, "--from-stage", "gen", "--to-stage", "gen", "--resume"])
            self.assertEqual(invoked, ["v4-predict", "gen"])
            self.assertEqual(fingerprint([token]), before)
            sampler.assert_called_once()
            (self.out / "sub-0001/v4/ft_2.pt").write_bytes(b"changed")
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                prism.main([*opts, "--from-stage", "gen"])
            sampler.assert_called_once()
