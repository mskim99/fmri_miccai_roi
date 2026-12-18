"""Offline CPU checks. No dataset, pretrained weights or TRELLIS installation needed."""

import csv
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from torch import nn

import evaluate
import inference
from train import model
import preprocess
import prism
from train import common as train
from inference import make_prompts
from train.model import Prism
from preprocess import read_items
from train.common import BalancedBatches


class PipelineTests(unittest.TestCase):
    def test_balanced_batches(self):
        items = [(s, j) for s in range(3) for j in range(4)]
        batches = list(BalancedBatches(items, 6))
        self.assertEqual(len(batches), 2)
        for batch in batches:
            self.assertEqual([items[i][0] for i in batch], [0, 0, 1, 1, 2, 2])
        self.assertEqual(sorted(i for batch in batches for i in batch), list(range(12)))

    def test_duplicate_uid(self):
        with TemporaryDirectory() as temp:
            split = Path(temp) / "split.txt"
            split.write_text("02691156/id1\n02958343/id1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_items(split)

    def test_prompts_use_predictions(self):
        data = {
            "name": ["02691156/id"],
            "classes": ["02691156", "02958343"],
            "cls_pred": np.array([1]),
            "app": np.array([[3.0, 0.0]]),
        }
        text, detail, runs = make_prompts(data, steer=True, beta=0.6)
        self.assertEqual(text["id"], "a car")
        self.assertEqual(detail["id"]["alpha"], 1.0)
        self.assertEqual(runs["id"]["branches"][1]["alpha"], 0.6)

    def test_bank_exclusion_and_updates(self):
        torch.manual_seed(7)
        model = Prism(
            [nn.Identity()],
            n_classes=13,
            n_subjects=1,
            bank=2,
            bank_c=2,
            vit_lin=0,
            n_query=2,
            bank_lam=0.9,
        )
        model.bank_h.normal_()
        model.bank_ok.fill_(True)
        before = model.bank_h.clone()
        patches = torch.randn(1, 2, 257, 256)
        subject = torch.tensor([0])
        model.eval()
        with torch.no_grad():
            profile, stats = model._bank(patches, subject, torch.tensor([0]))
            self.assertTrue(torch.equal(model.bank_h, before))
            self.assertEqual(stats["bank_w_max"].item(), 1.0)
            self.assertAlmostEqual(profile[0, 1].item(), 1.0, places=5)
            model.train()
            current = model.bank_cur(patches)
            model._bank(patches, subject, torch.tensor([0]))
            torch.testing.assert_close(model.bank_h[:, 0], 0.9 * before[:, 0] + 0.1 * current)
            self.assertTrue(torch.equal(model.bank_h[:, 1], before[:, 1]))


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        clean = patch.dict(os.environ, {}, clear=True)
        clean.start()
        self.addCleanup(clean.stop)

    def test_model_imports_are_shared(self):
        self.assertIs(prism.Prism, model.Prism)
        self.assertIs(prism.load_encoders, model.load_encoders)
        self.assertIs(train.Prism, model.Prism)
        self.assertIs(inference.build_from_ckpt, model.build_from_ckpt)

    def test_stage_and_train_alias_dispatch(self):
        with patch.object(train, "run_training") as run:
            prism.main(["a19", "--device", "cpu"])
            prism.main(["train", "--stage", "a19", "--device", "cpu"])
        self.assertEqual(run.call_count, 2)
        first, second = [dict(vars(call.args[0])) for call in run.call_args_list]
        self.assertEqual(first.pop("command"), "a19")
        self.assertEqual(second.pop("command"), "train")
        self.assertEqual(first, second)
        cfg = prism.Settings()
        stage = cfg.config.training.stages.a19
        previous = prism.optional_path(stage.init_from) or cfg.outputs / "s3/model_final.pt"
        self.assertEqual(first["init_from"], None if stage.resume else previous)

    def test_infer_and_predict_dispatch(self):
        with TemporaryDirectory() as tmp, patch.object(inference, "infer") as run:
            ckpt = Path(tmp) / "checkpoint.pt"
            ckpt.touch()
            for cmd in ("infer", "predict"):
                prism.main([cmd, "--out", tmp, "--ckpt", str(ckpt), "--device", "cpu"])
        first, second = run.call_args_list
        self.assertTrue(first.kwargs["with_prompts"])
        self.assertFalse(second.kwargs["with_prompts"])
        self.assertEqual(first.args[0].subs, prism.Settings().subject)
        cfg = prism.Settings()
        self.assertEqual(
            second.args[0].subs, cfg.subject if cfg.config.inference.fmri_sub else None
        )

    def test_reference_order_is_checked_before_resume(self):
        subjects = ["sub-0001"]
        refs = ["02958343/a", "02958343/b"]
        checkpoint = {"subs": subjects, "classes": preprocess.SYN, "references": refs}
        with self.assertRaisesRegex(ValueError, "Training objects"):
            train.load_stage(nn.Identity(), checkpoint, "s3", subjects, refs[::-1], resume=True)

    def test_stage_defaults_and_predecessors(self):
        cfg = prism.Settings()
        steps = cfg.config.training.stages
        for stage in steps.values():
            stage.resume = False
            stage.init_from = None
        for name, prev in (("s3", None), ("a19", "s3")):
            with self.subTest(name=name):
                args = prism.build_parser(cfg).parse_args([name])
                prism.train_settings(args, cfg)
                self.assertEqual(args.stage, name)
                self.assertEqual(args.bs, cfg.batch_size or 2 * len(cfg.subjects.split(",")))
                self.assertEqual(args.max_step, steps[name].max_step)
                self.assertEqual(args.out_dir, cfg.outputs / name)
                self.assertEqual(
                    args.init_from, cfg.outputs / prev / "model_final.pt" if prev else None
                )

    def test_resume_and_explicit_options(self):
        with patch.dict(
            os.environ, {"BS": "4", "SUBS": "sub-0001,sub-0006", "ENC_DIR": "enc", "OUT": "tmp-run"}
        ):
            cfg = prism.Settings(use_environment=True)
            parser = prism.build_parser(cfg)
            args = parser.parse_args(
                ["train", "--stage", "a19", "--resume", "--enc_path", "shared.pt"]
            )
            prism.train_settings(args, cfg)
            self.assertEqual(args.bs, 4)
            self.assertIsNone(args.init_from)
            self.assertIsNone(args.enc_dir)
            self.assertEqual(args.enc_path, "shared.pt")
            self.assertEqual(args.out_dir, Path("tmp-run/a19"))
            with self.assertRaisesRegex(ValueError, "--bs"):
                prism.train_settings(parser.parse_args(["s3", "--bs", "3"]), cfg)
            with self.assertRaisesRegex(ValueError, "--resume"):
                prism.train_settings(
                    parser.parse_args(["a19", "--resume", "--init_from", "x"]), cfg
                )

    def test_target_arguments_do_not_require_trellis(self):
        with (
            patch.object(preprocess, "prepare_frames") as frame_job,
            patch.object(preprocess, "prepare_appearance") as texture_job,
            patch.object(prism, "invoke") as run,
        ):
            prism.main(["prep", "--skip-dino", "--out", "custom-targets"])
            frame_job.assert_called_once()
            texture_job.assert_called_once()
            run.assert_not_called()
            prism.main(
                ["prep", "--no-skip-dino", "--model", "weights/img", "--out", "custom-targets"]
            )
            call = run.call_args.args[0]
            self.assertEqual(call[0], "dino")
            self.assertEqual(str(call[call.index("--model") + 1]), "weights/img")
            self.assertEqual(Path(call[call.index("--out") + 1]), Path("custom-targets/dino"))

    def test_gpu_worker_uses_tpy_once(self):
        with (
            patch.dict(os.environ, {"TPY": "gpu-python"}),
            patch.object(prism.subprocess, "run") as run,
        ):
            run.return_value.returncode = 0
            cfg = prism.Settings(use_environment=True)
            with patch.object(prism, "Settings", return_value=cfg):
                prism.main(["dino", "--dino-backend", "trellis", "--model", "my-model"])
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0][0], "gpu-python")
            self.assertNotIn("TPY", run.call_args.kwargs["env"])
            self.assertEqual(os.environ["TPY"], "gpu-python")

    def test_inference_paths_and_transfer(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            ck = base / "old.pt"
            ck.touch()
            cfg = prism.Settings()
            args = prism.build_parser(cfg).parse_args(
                [
                    "infer",
                    "--out",
                    tmp,
                    "--ckpt",
                    str(ck),
                    "--subs",
                    "sub-0001",
                    "--fmri_sub",
                    "sub-0009",
                    "--perceptive",
                    "keep",
                    "--film_off",
                    "0",
                ]
            )
            prism.infer_settings(args, cfg)
            folder = inference.prediction_folder(args, "sub-0001")
            self.assertEqual(folder.name, "sub-0009_as01_keep")
            folder.mkdir()
            with self.assertRaises(FileExistsError):
                prism.infer_settings(args, cfg)

    def test_default_and_token_only_generation(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in ("prompt_text.json", "steer.json"):
                (base / name).write_text("{}")
            cfg = prism.Settings()
            parser = prism.build_parser(cfg)
            args = parser.parse_args(["gen", "--subject-dir", tmp])
            prism.trellis_settings(args, cfg)
            self.assertEqual(args.slat_text, base / "prompt_text.json")
            self.assertEqual(args.slat_steer, base / "steer.json")
            self.assertEqual(args.pred, base / "tokens")
            self.assertEqual(args.out, base / "meshes")
            args = parser.parse_args(["gen", "--pred", "mytokens", "--out", "generated"])
            prism.trellis_settings(args, cfg)
            self.assertIsNone(args.slat_text)
            self.assertIsNone(args.slat_steer)

    def test_prompt_and_category_output(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = folder / "components.npz"
            np.savez(
                data,
                name=["02958343/a", "other/b"],
                classes=["02958343"],
                cls=[0, -1],
                cls_pred=[0, 0],
                app=np.zeros((2, 2)),
            )
            out = folder / "text.json"
            prism.main(["prompts", "--comp", str(data), "--out", str(out)])
            self.assertEqual(json.loads(out.read_text()), {"a": "a car", "b": "a car"})
            _, scores = evaluate.load_components(data)
            self.assertEqual(scores["category_accuracy"], 1.0)
            self.assertEqual(scores["known_objects"], 1)

    def test_training_pca_ignores_test_descriptors(self):
        rng = np.random.default_rng(25)
        keys = [f"02958343/i{i}" for i in range(6)]
        features = {
            "keys": keys,
            "tex_ob": rng.normal(size=(6, 12)),
            "band_hi": rng.normal(size=(6,)),
        }
        target = preprocess.appearance_targets(keys[:5], keys[5:], features)
        features["tex_ob"][-1] += 100
        changed = preprocess.appearance_targets(keys[:5], keys[5:], features)
        np.testing.assert_array_equal(target["app"][:5], changed["app"][:5])
        np.testing.assert_array_equal(target["Vt"], changed["Vt"])

    def test_bundled_encoder_config(self):
        path = prism.ROOT / "mind3d_pp.yaml"
        self.assertTrue(path.is_file(), f"Missing packaged config at {path}")
        expected = OmegaConf.load(path).model.params.fmri_encoder_config
        with patch.object(model, "EncoderConfig", side_effect=AssertionError("Used fallback")):
            self.assertEqual(model.encoder_config(), expected)

    def test_encoder_repo_override_for_training_and_inference(self):
        parser = prism.build_parser(prism.Settings())
        default = model.encoder_config()
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "mind3d_pp.yaml"
            custom = OmegaConf.create({"model": {"params": {"fmri_encoder_config": default}}})
            custom.model.params.fmri_encoder_config.encoder_depth = default.encoder_depth + 1
            OmegaConf.save(custom, dest)
            for command in ("s3", "a19", "infer", "predict"):
                with self.subTest(command=command):
                    args = parser.parse_args([command, "--repo", tmp])
                    cfg = model.encoder_config(args.repo)
                    self.assertEqual(cfg.encoder_depth, default.encoder_depth + 1)
        self.assertEqual(model.encoder_config(), default)

    def test_encoder_defaults_and_subject_filenames(self):
        cfg = model.EncoderConfig()
        self.assertEqual((cfg.image_size, cfg.patch_size, cfg.encoder_depth), ((256, 256), 16, 24))
        args = prism.build_parser(prism.Settings()).parse_args(["s3", "--enc_dir", "model"])
        self.assertEqual(
            model.encoder_paths(args, ["sub-0001", "sub-0006"]),
            ["model/sub01_encoder.pt", "model/sub06_encoder.pt"],
        )


class YamlTests(unittest.TestCase):
    """Use temporary files so a researcher's local paths and weights stay untouched."""

    def setUp(self):
        clean = patch.dict(os.environ, {}, clear=True)
        clean.start()
        self.addCleanup(clean.stop)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "run.yaml"
        self.settings = OmegaConf.load(prism.ROOT / "mind3d_pp.yaml")
        self.settings.preprocessing.dino_backend = "trellis"
        self.settings.use_environment = False
        self.settings.paths.workspace = str(self.root)
        self.settings.paths.outputs = str(self.root / "results")
        self.settings.paths.names = None
        self.settings.paths.default_encoder = "default.pt"
        self.settings.trellis.gen_names = None
        self.settings.paths.meshes = "${paths.prediction}/meshes"
        self.settings.paths.rendered = "${paths.prediction}/render"
        self.settings.inference.fmri_sub = None
        self.settings.inference.film_off = False
        self.settings.inference.perceptive = "keep"
        self.settings.paths.run = "${paths.outputs}/inference"
        self.settings.paths.checkpoint = "${paths.outputs}/s3/model_final.pt"
        self.settings.paths.prediction = "${paths.run}/${inference.subject}_keep"
        self.settings.paths.encoder = "encoder.pt"
        self.settings.paths.encoders = None
        self.settings.training.subjects = ["sub-0001", "sub-0006"]
        self.settings.training.batch_size = None
        self.settings.inference.subject = "sub-0006"
        self.settings.trellis.python = None

    def save(self):
        OmegaConf.save(self.settings, self.file)
        return prism.Settings(self.file)

    def test_yaml_controls_preprocessing_and_training(self):
        y = self.settings
        y.paths.data, y.paths.targets, y.paths.luma = "brain", "shape", "render.json"
        y.preprocessing.workers, y.preprocessing.view, y.preprocessing.thr = 2, 4, 210
        y.training.batch_size, y.training.workers = 6, 0
        y.training.stages.s3 = {"max_step": 95, "val_every": 9, "save_every": 15}
        y.training.save_steps = [7, 12]
        y.learning_rate, y.training.bank_c, y.training.lam_tok = 0.0003, 16, 0.5
        y.model.params.fmri_encoder_config.encoder_depth = 3
        cfg = self.save()
        parser = prism.build_parser(cfg)
        prep = parser.parse_args(["prep"])
        self.assertEqual((prep.data_root, prep.out), (Path("brain"), Path("shape")))
        self.assertEqual((prep.workers, prep.view, prep.thr), (2, 4, 210))
        self.assertEqual(parser.parse_args(["bri"]).render_luma, Path("render.json"))
        with patch.object(train, "run_training") as run:
            prism.main(["s3", "--config", str(self.file)])
        args = run.call_args.args[0]
        self.assertEqual((args.subs, args.bs), ("sub-0001,sub-0006", 6))
        self.assertEqual((args.data_root, args.tgt), (prep.data_root, prep.out))
        self.assertEqual((args.enc_path, args.workers, args.save_steps), ("encoder.pt", 0, "7,12"))
        self.assertEqual((args.lr, args.bank_c, args.lam_tok), (0.0003, 16, 0.5))
        self.assertEqual((args.max_step, args.val_every, args.save_every), (95, 9, 15))
        self.assertEqual(model.encoder_config(args.repo).encoder_depth, 3)

    def test_old_default_migrates_but_custom_checkpoint_wins(self):
        y = self.settings
        y.paths.checkpoint = "${paths.outputs}/p10/model_final.pt"
        y.training.stages.p10 = {"max_step": 1000}
        y.training.stages.a19.init_from = "${paths.outputs}/p10/model_final.pt"
        cfg = self.save()
        self.assertEqual(cfg.checkpoint, self.root / "results/s3/model_final.pt")
        self.assertNotIn("p10", cfg.config.training.stages)
        self.assertIsNone(cfg.config.training.stages.a19.init_from)
        self.assertEqual(self.dry("infer", "--ckpt", "other.pt")["ckpt"], "other.pt")
        y.paths.checkpoint = "chosen/custom.pt"
        self.assertEqual(self.save().checkpoint, Path("chosen/custom.pt"))

    def test_cli_environment_yaml_precedence(self):
        self.settings.training.batch_size = 6
        self.settings.paths.encoders = "encoders"
        self.settings.paths.encoder = None
        cfg = self.save()
        args = prism.build_parser(cfg).parse_args(["s3"])
        prism.train_settings(args, cfg)
        self.assertEqual((args.enc_dir, args.bs), ("encoders", 6))
        env = {"OUT": "other", "SUB": "sub-0007", "ENC": "env.pt", "BS": "8"}
        with patch.dict(os.environ, env):
            cfg = prism.Settings(self.file)
            self.assertEqual(cfg.prediction, self.root / "results/inference/sub-0006_keep")
            self.assertEqual((cfg.batch_size, cfg.encoders), (6, "encoders"))
            self.settings.use_environment = True
            cfg = self.save()
            self.assertEqual(cfg.prediction, Path("other/inference/sub-0007_keep"))
            self.assertEqual(cfg.checkpoint, Path("other/s3/model_final.pt"))
            parser = prism.build_parser(cfg)
            args = parser.parse_args(["s3"])
            prism.train_settings(args, cfg)
            self.assertEqual((args.bs, args.enc_path, args.enc_dir), (8, "env.pt", None))
            args = parser.parse_args(["s3", "--bs", "4", "--enc_dir", "explicit"])
            prism.train_settings(args, cfg)
            self.assertEqual((args.bs, args.enc_dir, args.enc_path), (4, "explicit", None))

    def test_prediction_used_for_infer_gen_and_score(self):
        y = self.settings
        checkpoint = self.root / "prism.pt"
        checkpoint.touch()
        folder = self.root / "one prediction"
        y.paths.prediction, y.paths.checkpoint = str(folder), str(checkpoint)
        y.paths.names = "subset.txt"
        y.inference.batch_size = 5
        y.trellis.image_model, y.trellis.text_model = "img", "text"
        y.trellis.repo = "vendor"
        cfg = self.save()
        with patch.object(inference, "infer") as run:
            prism.main(["--config", str(self.file), "infer"])
        args = run.call_args.args[0]
        self.assertEqual((args.subs, args.bs, args.names), ("sub-0006", 5, Path("subset.txt")))
        self.assertEqual(inference.prediction_folder(args, args.subs), folder)
        folder.mkdir()
        for f in ("prompt_text.json", "steer.json"):
            (folder / f).write_text("{}")
        parser = prism.build_parser(cfg)
        gen = parser.parse_args(["gen"])
        prism.trellis_settings(gen, cfg)
        self.assertEqual((gen.pred, gen.out), (folder / "tokens", folder / "meshes"))
        self.assertEqual(
            (gen.model, gen.text_model, gen.trellis_repo), ("img", "text", Path("vendor"))
        )
        self.assertEqual(parser.parse_args(["score"]).components, folder / "components.npz")
        explicit = parser.parse_args(["infer", "--out", str(self.root / "manual")])
        prism.infer_settings(explicit, cfg)
        self.assertEqual(
            inference.prediction_folder(explicit, explicit.subs), self.root / "manual/sub-0006_keep"
        )

    def dry(self, *opts):
        output = StringIO()
        with redirect_stdout(output):
            prism.main([*opts, "--config", str(self.file), "--dry-run"])
        return json.loads(output.getvalue())

    def test_experiment_defaults_with_old_config(self):
        del self.settings.a11, self.settings.a12
        self.settings.paths.targets = "custom-targets"
        self.save()
        self.assertEqual(self.dry("a11-train")["latents"], "custom-targets/slat")
        self.assertEqual(self.dry("a11-run")["generation_runs"], 21)
        self.assertEqual(self.dry("a11-run", "--app-seeds")["generation_runs"], 9)
        self.assertEqual(self.dry("a12")["gpu"], 1)
        self.assertFalse((self.root / "results").exists())

    def test_a11_data_check_stays_in_cpu_interpreter(self):
        self.settings.trellis.python = "/unused/python"
        cfg = self.save()
        ann = cfg.data / "annotations"
        ann.mkdir(parents=True)
        (ann / "core_test_list.txt").write_text("02958343/c\n")
        (ann / "core_train_list.txt").write_text("02958343/a\n02958343/b\n")
        slat = cfg.targets / "slat"
        slat.mkdir(parents=True)
        for uid in "ab":
            np.savez(slat / f"{uid}.npz", coords=[[0, 1, 2]], feats=[[1.0, 2.0]])
        out = StringIO()
        with patch.object(prism, "invoke") as worker, redirect_stdout(out):
            prism.main(["a11-train", "--check-data", "--config", str(self.file)])
        worker.assert_not_called()
        self.assertEqual(
            json.loads(out.getvalue()),
            {
                "train": 1,
                "validation": 1,
                "channels": 2,
                "min_coords": 1,
                "max_coords": 1,
                "categories": 1,
            },
        )

    def test_a11_summary_keeps_color_metrics_and_omits_counts(self):
        rows = {
            42: {"PSNR": 12, "objects": 2, "color": {"chroma": 4}},
            43: {"PSNR": 18, "objects": 2, "color": {"chroma": 6}},
        }
        summary = prism.seed_summary(rows)
        self.assertEqual(summary["mean"], {"chroma": 5.0, "PSNR": 15.0})
        self.assertEqual(summary["std"]["chroma"], 1.0)

    def test_experiment_worker_and_visible_gpu_mapping(self):
        self.settings.trellis.python = "/separate/trellis/python"
        self.settings.evaluation.gpu = 1
        self.save()
        with (
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3,2"}),
            patch.object(
                prism.subprocess, "run", return_value=SimpleNamespace(returncode=0)
            ) as run,
        ):
            for options, python, visible in (
                (["render"], self.settings.trellis.python, "2"),
                (["score", "--device", "cuda", "--gpu", "0"], sys.executable, "3"),
                (["a11-train", "--check"], self.settings.trellis.python, "3,2"),
            ):
                prism.main([*options, "--config", str(self.file)])
                self.assertEqual(run.call_args.args[0][0], python)
                self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], visible)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3,2")

    def test_a11_controlled_comparisons(self):
        self.settings.trellis.txt_ft = "must-not-leak.pt"
        self.settings.trellis.app_seed = 234
        cfg = self.save()
        p = cfg.prediction
        (p / "tokens").mkdir(parents=True)
        np.save(p / "tokens/car.npy", np.zeros((1, 2)))
        np.savez(
            p / "components.npz",
            name=["03001627/car"],
            classes=["02958343"],
            cls_pred=[0],
            cls=[-1],
            app=[[1.0]],
        )
        weights = self.root / "weights.pt"
        weights.write_bytes(b"training placeholder")
        parser = prism.build_parser(cfg)
        jobs = []

        def worker(cmd, cfg, *, gpu):
            self.assertTrue(gpu)
            args = parser.parse_args(list(map(str, cmd)))
            prism.trellis_settings(args, cfg)
            jobs.append(args)

        options = [
            "a11-run",
            "--config",
            str(self.file),
            "--seeds",
            "42",
            "--app-seeds",
            "101",
            "102",
            "--no-evaluate",
            "--weights",
            str(weights),
        ]
        with patch.object(prism, "invoke", worker), redirect_stdout(StringIO()):
            prism.main(options)
            self.assertEqual(len(jobs), 9)
            self.assertEqual(len({job.out for job in jobs}), 9)
            self.assertEqual([job.app_seed for job in jobs], [None, 101, 102] * 3)
            self.assertEqual(len({job.coords_dir for job in jobs if job.app_seed}), 1)
            self.assertEqual([job.txt_ft for job in jobs], [None] * 3 + [weights] * 6)
            for i, job in enumerate(jobs):
                self.assertEqual(json.loads(job.slat_text.read_text()), {"car": "a car"})
                spec = json.loads(job.slat_steer.read_text())["car"]
                if i < 6:
                    self.assertEqual(spec["branches"][0]["ortho_to"], 1)
                    self.assertEqual(spec["branches"][1]["alpha"], 0.6)
                else:
                    self.assertNotIn("ortho_to", spec)
                    self.assertNotIn("branches", spec)
            weights.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed inputs"):
                args = parser.parse_args([options[0], *options[3:]])
                prism.experiment_settings(args, cfg)
                prism.run_a11(args, cfg)

    def test_a12_each_round_uses_original_and_status_does_not_render(self):
        self.save()
        source = self.root / "original/car/car.glb"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"source")
        root = self.root / "gains"
        options = [
            "a12",
            "--config",
            str(self.file),
            "--glb",
            str(source.parents[1]),
            "--out",
            str(root),
            "--no-evaluate",
        ]

        def render(args, cfg, meshes, output, views):
            self.assertEqual(args.gpu, 1)
            b = {"round_0": 50, "round_1": 80, "round_2": 99}[output.parent.name]
            (output / "car").mkdir(parents=True)
            Image.new("RGBA", (2, 2), (b, b, b, 255)).save(output / "car/0.png")

        with (
            patch.object(preprocess, "target_brightness", return_value=100),
            patch.object(inference, "tex_p99", return_value=0.2),
            patch.object(inference, "scale_glb") as scale,
            patch.object(prism, "render_job", side_effect=render) as worker,
            redirect_stdout(StringIO()),
        ):
            prism.main(options)
            self.assertEqual(worker.call_count, 3)
            self.assertEqual(
                [(c.args[0], c.args[2]) for c in scale.call_args_list],
                [(source, 2.0), (source, 2.5)],
            )
            out = StringIO()
            with redirect_stdout(out):
                prism.main([*options, "--status"])
            self.assertEqual(worker.call_count, 3)
            status = json.loads(out.getvalue())["external"]
            self.assertEqual(status["summary"]["rounds"][-1]["mae"], 1.0)
            self.assertFalse(status["rounds"][-1]["missing"])

    def test_dry_run_resolves_stage_without_writing(self):
        y = self.settings
        y.training.stages.a19.max_step = 127
        y.training.stages.a19.init_from = "/external/s3.pt"
        y.training.stages.a19.resume = False
        self.save()
        args = self.dry("a19")
        self.assertEqual(args["config_file"], str(self.file))
        self.assertEqual(
            (args["init_from"], args["max_step"], args["bs"]), ("/external/s3.pt", 127, 4)
        )
        self.assertEqual(args["out_dir"], str(self.root / "results/a19"))
        self.assertIsNone(self.dry("a19", "--resume")["init_from"])
        y.training.stages.a19.resume = True
        self.save()
        self.assertTrue(self.dry("a19")["resume"])
        self.assertFalse(self.dry("a19", "--no-resume")["resume"])
        self.assertEqual(list(self.root.iterdir()), [self.file])

    def test_shape_zip_and_short_uid(self):
        from contextlib import ExitStack
        from zipfile import ZipFile

        cfg = self.save()
        uid = "ed35478403ae873943cf31d2bcc8f4"
        root = self.root / "ShapeNetCore"
        root.mkdir()
        pred = cfg.meshes / uid / (uid + ".glb")
        pred.parent.mkdir(parents=True)
        pred.write_bytes(b"prediction")
        args = SimpleNamespace(pred_mesh=cfg.meshes, gt_mesh=root)
        objects = [("02691156", uid)]
        with ZipFile(root / "02691156.zip", "w") as archive:
            archive.writestr(
                f"ShapeNetCore.v2/02691156/00{uid}/models/model_normalized.obj", b"reference"
            )
            archive.writestr(f"03001627/{uid}/models/model_normalized.obj", b"wrong category")
        with ExitStack() as stack:
            pairs, missing = evaluate.mesh_inputs(args, objects, stack)
            self.assertEqual(missing, {"pred_mesh": [], "gt_mesh": []})
            self.assertEqual(pairs[0][0], pred)
            archive, member = pairs[0][1]
            self.assertEqual(archive.read(member), b"reference")
        self.assertIsNone(archive.fp)
        obj = root / "02691156" / ("00" + uid) / "models/model_normalized.obj"
        obj.parent.mkdir(parents=True)
        obj.write_bytes(b"unpacked")
        with ExitStack() as stack:
            pairs, _ = evaluate.mesh_inputs(args, objects, stack)
            self.assertEqual(pairs[0][1], obj)
            with self.assertRaisesRegex(ValueError, "same file"):
                evaluate.mesh_inputs(
                    SimpleNamespace(pred_mesh=cfg.meshes, gt_mesh=cfg.meshes), objects, stack
                )

    def test_score_check_reports_all_missing_paths_without_sampling(self):
        cfg = self.save()
        cfg.prediction.mkdir(parents=True)
        np.savez(
            cfg.prediction / "components.npz",
            name=["02691156/p", "02691156/q"],
            classes=["02691156"],
            cls=[0, 0],
            cls_pred=[0, 0],
        )
        cfg.meshes.mkdir()
        (cfg.meshes / "q.glb").write_bytes(b"placeholder")
        out = StringIO()
        with patch.object(evaluate, "sample_points") as sample, redirect_stdout(out):
            with self.assertRaises(SystemExit) as exit_code:
                prism.main(
                    [
                        "score",
                        "--config",
                        str(self.file),
                        "--mesh",
                        "--image",
                        "--views",
                        "1",
                        "--check-files",
                    ]
                )
            self.assertEqual(exit_code.exception.code, 1)
            sample.assert_not_called()
        result = json.loads(out.getvalue())
        self.assertFalse(result["ok"])
        self.assertEqual(result["pred_mesh"]["missing"], ["02691156/p"])
        self.assertEqual(result["gt_mesh"]["missing"], ["02691156/p", "02691156/q"])
        self.assertEqual(result["gt_views"]["missing"], ["p/0.png", "q/0.png"])

    def test_explicit_image_only_ignores_yaml_fpd(self):
        self.settings.evaluation.fpd_checkpoint = "/not/needed/for/image.pt"
        self.save()
        args = self.dry("score", "--no-mesh", "--image")
        self.assertIsNone(args["gt_mesh"])
        self.assertIsNone(args["fpd_checkpoint"])
        self.assertIsNotNone(args["pred_views"])

    def test_legacy_score_enables_full_table_and_supports_opt_out(self):
        ev = self.settings.evaluation
        if "all_metrics" in ev:
            del ev.all_metrics
        ev.mesh = ev.image = ev.lpips = ev.nway = False
        ev.fpd_checkpoint = None
        cfg = self.save()
        opts = self.dry("score", "--mesh", "--image")
        self.assertTrue(all(opts[k] for k in ("nway", "lpips", "auto_fpd", "all_metrics")))
        self.assertEqual(opts["csv"], str(cfg.prediction / "scores.csv"))
        self.assertEqual(opts["output"], str(cfg.prediction / "scores.json"))
        self.assertFalse(cfg.prediction.exists())
        self.assertIsNone(self.dry("score", "--all", "--check-files")["output"])
        basic = self.dry("score", "--mesh", "--image", "--no-all-metrics")
        self.assertFalse(any(basic[k] for k in ("lpips", "nway", "auto_fpd", "csv")))
        self.assertFalse(self.dry("score", "--mesh")["all_metrics"])
        self.assertFalse(self.dry("score", "--image")["all_metrics"])
        ev.all_metrics = True
        ev.method = "subject 1"
        ev.fpd_checkpoint = "custom.pth"
        self.save()
        custom = self.dry("score", "--output", "x/custom.json")
        self.assertTrue(custom["all_metrics"])
        self.assertFalse(custom["auto_fpd"])
        self.assertEqual((custom["csv"], custom["method"]), ("x/custom.csv", "subject 1"))

    def test_metric_table_order_units_precision_and_missing_metrics(self):
        path = self.root / "table.csv"
        row = {
            "2way_top1": 0.81232,
            "10way_top1": 0.6412,
            "FPD": 2.0133,
            "CD_x100": 1.3841,
            "EMD_x100": 10.7632,
            "LPIPS": 0.2011,
            "PSNR": 14.297,
            "SSIM": 0.7761,
        }
        evaluate.metric_table(path, [("Ours, 1", row), ("Ours, 2", {**row, "PSNR": "Infinity"})])
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        self.assertEqual(
            rows[0],
            ["Methods", "2-way↑", "10-way↑", "FPD↓", "CD↓", "EMD↓", "LPIPS↓", "PSNR↑", "SSIM↑"],
        )
        self.assertEqual(
            rows[1],
            ["Ours, 1", "0.812", "0.641", "2.013", "1.384", "10.763", "0.201", "14.30", "0.776"],
        )
        self.assertEqual(rows[2][-2], "Infinity")
        self.assertEqual(row["PSNR"], 14.297)
        with self.assertRaisesRegex(ValueError, "FPD"):
            evaluate.metric_table(path, [("invalid", {**row, "FPD": None})])

    def test_full_score_checks_cohort_and_views_before_models(self):
        self.settings.evaluation.fpd_checkpoint = None
        cfg = self.save()
        cfg.prediction.mkdir(parents=True)
        np.savez(
            cfg.prediction / "components.npz",
            name=["02958343/x"],
            classes=["02958343"],
            cls=[0],
            cls_pred=[0],
        )
        out = StringIO()
        with (
            patch.object(evaluate, "_load_pointnet") as load,
            redirect_stdout(out),
            self.assertRaises(SystemExit),
        ):
            prism.main(["score", "--all", "--check-files", "--config", str(self.file)])
        load.assert_not_called()
        result = json.loads(out.getvalue())
        self.assertFalse(result["ok"])
        self.assertIn("two objects", result["fpd_error"])
        self.assertEqual(result["fpd_checkpoint"]["mode"], "auto")
        self.assertIn("x/0.png", result["pred_views"]["missing"])
        self.assertFalse((cfg.prediction / "scores.csv").exists())

    def test_a11_full_score_uses_meshes_from_the_current_seed(self):
        self.settings.evaluation.all_metrics = True
        self.settings.evaluation.device = "cpu"
        cfg = self.save()
        folder = self.root / "A" / "seed_42"
        folder.mkdir(parents=True)
        (folder / "scores.json").write_text("{}")
        args = SimpleNamespace(
            out=self.root,
            components=self.root / "components.npz",
            frames=self.root / "frames",
            gpu=0,
            command="a11-run",
        )
        with patch.object(prism, "invoke") as run:
            prism.score_job(args, cfg, folder, folder / "meshes", self.root / "uids.txt")
        cmd = list(map(str, run.call_args.args[0]))
        resolved = prism.build_parser(cfg).parse_args(cmd)
        prism.score_settings(resolved, cfg, cmd)
        self.assertEqual(resolved.pred_mesh, folder / "meshes")
        self.assertEqual(resolved.pred_views, folder / "render")
        self.assertEqual(resolved.csv, folder / "scores.csv")
        self.assertTrue(resolved.all_metrics)
        self.assertEqual(resolved.method, str(Path("A") / "seed_42"))

    def test_render_and_evaluation_from_yaml(self):
        y = self.settings
        y.paths.meshes, y.paths.rendered = "mygeom", "myrender"
        y.paths.gt_mesh, y.paths.gt_views = "refgeom", "refviews"
        y.rendering.res, y.rendering.views, y.rendering.elev = 384, 4, 20
        y.evaluation.mesh, y.evaluation.image, y.evaluation.samples = True, True, 512
        y.evaluation.nway, y.evaluation.lpips, y.evaluation.fpd_checkpoint = False, False, None
        y.evaluation.trials, y.evaluation.device = 20, "cuda:1"
        self.save()
        render = self.dry("render")
        self.assertEqual((render["glb"], render["out"]), ("mygeom", "myrender"))
        self.assertEqual((render["res"], render["views"], render["elev"]), (384, 4, 20))
        score = self.dry("score")
        self.assertEqual(
            (score["pred_mesh"], score["gt_mesh"], score["samples"]), ("mygeom", "refgeom", 512)
        )
        self.assertEqual(
            (score["pred_views"], score["gt_views"], score["views"]), ("myrender", "refviews", 4)
        )
        self.assertEqual((score["trials"], score["device"]), (20, "cuda:1"))
        self.assertIsNone(self.dry("score", "--no-mesh")["pred_mesh"])

    def test_transfer_paths_agree_across_commands(self):
        y = self.settings
        y.paths.prediction = None
        y.inference.fmri_sub, y.inference.perceptive = "sub-0009", "mean"
        y.inference.film_off, y.inference.detail_scale = True, 0.77
        y.trellis.texture_size, y.trellis.simplify = 256, 0.5
        self.save()
        dest = self.root / "results/inference/sub-0009_as06_mean_filmoff"
        infer = self.dry("infer")
        self.assertEqual((infer["prediction_dir"], infer["detail_scale"]), (str(dest), 0.77))
        gen = self.dry("gen")
        self.assertEqual((gen["pred"], gen["out"]), (str(dest / "tokens"), str(dest / "meshes")))
        self.assertEqual((gen["texture_size"], gen["simplify"]), (256, 0.5))
        self.assertEqual(self.dry("score")["components"], str(dest / "components.npz"))
        self.assertEqual(self.dry("render")["out"], str(dest / "render"))

    def test_dino_cli_and_yaml_backend_selection(self):
        self.settings.trellis.python = "external-python"
        self.settings.preprocessing.dino_backend = "dinov2"
        self.save()
        with (
            patch.object(inference, "run_dinov2") as direct,
            patch.object(prism, "invoke") as worker,
        ):
            prism.main(["dino", "--config", str(self.file), "--device", "cpu"])
            self.assertEqual(direct.call_args.args[0].device, "cpu")
            worker.assert_not_called()
            prism.main(["dino", "--config", str(self.file), "--dino-backend", "trellis"])
            self.assertTrue(worker.call_args.kwargs["gpu"])
            direct.assert_called_once()

    def test_prep_forwards_standalone_dino_to_current_python(self):
        self.settings.trellis.python = "external-python"
        self.save()
        with (
            patch.object(preprocess, "prepare_frames"),
            patch.object(preprocess, "prepare_appearance"),
            patch.object(prism, "invoke") as worker,
        ):
            prism.main(
                [
                    "prep",
                    "--config",
                    str(self.file),
                    "--no-skip-dino",
                    "--device",
                    "cpu",
                    "--dino-backend",
                    "dinov2",
                ]
            )
            args = worker.call_args.args[0]
            self.assertEqual(args[0], "dino")
            self.assertEqual(args[args.index("--dino-backend") + 1], "dinov2")
            self.assertEqual(args[args.index("--device") + 1], "cpu")
            self.assertFalse(worker.call_args.kwargs["gpu"])

    def test_standalone_writes_normalized_dino_target_without_trellis(self):
        class Encoder(nn.Module):
            def forward(self, batch, *, is_training):
                self.seen = batch.shape, is_training
                return {"x_prenorm": torch.arange(1024, dtype=torch.float32).expand(1, 1374, -1)}

        self.settings.trellis.python = "missing-worker"
        self.settings.preprocessing.dino_backend = "dinov2"
        self.settings.paths.targets = str(self.root / "targets")
        cfg = self.save()
        folder = cfg.targets / "frames" / "example"
        folder.mkdir(parents=True)
        pixels = np.full((64, 64, 3), 255, np.uint8)
        pixels[16:48, 12:50] = (5, 100, 200)
        Image.fromarray(pixels).save(folder / "0.png")
        encoder = Encoder()
        with (
            patch.object(torch.hub, "load", return_value=encoder) as loader,
            patch.object(inference, "load_pipeline", side_effect=AssertionError("loaded TRELLIS")),
            patch.dict(sys.modules, {"trellis": None, "trellis.pipelines": None}),
        ):
            prism.main(
                [
                    "dino",
                    "--config",
                    str(self.file),
                    "--device",
                    "cpu",
                    "--thr",
                    "235",
                    "--view",
                    "0",
                ]
            )
        self.assertEqual(loader.call_args.args[1], "dinov2_vitl14_reg")
        self.assertEqual(encoder.seen, ((1, 3, 518, 518), True))
        saved = np.load(cfg.targets / "dino/example.npy")
        self.assertEqual((saved.shape, saved.dtype), ((1374, 1024), np.float16))
        self.assertAlmostEqual(float(saved[0].astype(np.float32).std()), 1.0, places=3)
        self.assertTrue(np.isfinite(saved).all())

    def test_missing_package_error_names_the_interpreter_and_yaml(self):
        with (
            patch.dict(sys.modules, {"trellis": None, "trellis.pipelines": None}),
            patch.object(torch.cuda, "is_available", return_value=False),
            self.assertRaises(ValueError) as failure,
        ):
            inference._trellis_class(SimpleNamespace(trellis_repo=None))
        self.assertIn(sys.executable, str(failure.exception))
        self.assertIn("trellis.repo", str(failure.exception))

    def test_check_trellis_uses_selected_worker(self):
        self.settings.trellis.python = "external-python"
        self.save()
        with patch.object(prism.subprocess, "run") as worker:
            worker.return_value.returncode = 0
            prism.main(["check-trellis", "--config", str(self.file)])
            cmd = worker.call_args.args[0]
            self.assertEqual((cmd[0], cmd[-1]), ("external-python", "check-trellis"))
            self.assertEqual(worker.call_args.kwargs["env"]["PRISM_GPU_WORKER"], "1")

    def test_gpu_worker_forwards_yaml_once(self):
        self.settings.trellis.python = "other-python"
        self.save()
        with patch.object(prism.subprocess, "run") as run:
            run.return_value.returncode = 0
            prism.main(["dino", "--config", str(self.file)])
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[0], "other-python")
            self.assertEqual(cmd[2:], ["--config", str(self.file), "dino"])
            with (
                patch.dict(os.environ, run.call_args.kwargs["env"]),
                patch.object(inference, "run_trellis") as worker,
            ):
                prism.main(cmd[2:])
                worker.assert_called_once()
            run.assert_called_once()


class A11ModelTests(unittest.TestCase):
    @staticmethod
    def flow():
        flow = nn.Module()
        flow.blocks = nn.ModuleList([nn.Module(), nn.Module()])
        for block in flow.blocks:
            block.cross_attn = nn.Module()
            block.cross_attn.to_q = nn.Linear(3, 3)
            block.cross_attn.to_kv = nn.Linear(4, 6)
            block.other = nn.Linear(3, 3)
        return flow

    def test_adapter_step_freezes_base_and_keys_and_roundtrips(self):
        flow, fresh = self.flow(), self.flow()
        fresh.load_state_dict(flow.state_dict())
        original = dict(flow.named_parameters())
        adapters = model.inject_lora(flow, rank=2, alpha=4.0)
        self.assertEqual(len(adapters), 8)
        self.assertEqual({p for p in flow.parameters() if p.requires_grad}, set(adapters.values()))
        q, context = torch.ones(2, 3), torch.ones(2, 4)
        for block in flow.blocks:
            attn = block.cross_attn
            for layer, x in ((attn.to_q, q), (attn.to_kv, context)):
                self.assertEqual(torch.count_nonzero(layer.lora_B).item(), 0)
                self.assertTrue(torch.equal(layer(x), layer.base(x)))
                with torch.no_grad():
                    layer.lora_A.fill_(0.5)
                layer(x).sum().backward()
        torch.optim.SGD(adapters.values(), lr=0.01).step()
        for name, param in original.items():
            self.assertFalse(param.requires_grad)
            self.assertTrue(torch.equal(param, fresh.state_dict()[name]))

        state = model.merged_lora_weights(flow)
        self.assertEqual(len(state), 4)
        for value in state.values():
            self.assertEqual((value.dtype, value.device.type), (torch.float32, "cpu"))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "ft_best.pt"
            torch.save(state, path)
            inference.load_text_weights(SimpleNamespace(models={"slat_flow_model": fresh}), path)
        for block, loaded in zip(flow.blocks, fresh.blocks):
            attn = block.cross_attn
            key, value = attn.to_kv(context).chunk(2, dim=-1)
            k0, v0 = attn.to_kv.base(context).chunk(2, dim=-1)
            self.assertTrue(torch.equal(key, k0))
            self.assertFalse(torch.equal(value, v0))
            self.assertFalse(torch.equal(attn.to_q(q), attn.to_q.base(q)))
            torch.testing.assert_close(attn.to_q(q), loaded.cross_attn.to_q(q))
            torch.testing.assert_close(attn.to_kv(context), loaded.cross_attn.to_kv(context))

    def test_reject_bad_merged_weights_before_any_copy(self):
        flow = self.flow()
        text = SimpleNamespace(models={"slat_flow_model": flow})
        before = {name: p.clone() for name, p in flow.named_parameters()}
        weights = {
            k: v + 1 for k, v in before.items() if "cross_attn" in k and k.endswith("weight")
        }
        last = weights.pop("blocks.1.cross_attn.to_kv.weight")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.pt"
            for invalid in (
                {"lora_A": last},
                {},
                {"blocks.1.cross_attn.to_kv.weight": last[:2]},
                {"blocks.1.cross_attn.to_kv.weight": last * float("nan")},
            ):
                torch.save({**weights, **invalid}, path)
                with self.assertRaises(ValueError):
                    inference.load_text_weights(text, path)
                for name, p in flow.named_parameters():
                    self.assertTrue(torch.equal(p, before[name]))

    def test_sparse_normalization_and_per_object_flow_matching(self):
        stats = {"mean": [1.0, 3.0], "std": [2.0, 4.0]}
        mean, std = train._slat_normalization(stats, stats)
        with self.assertRaises(ValueError):
            train._slat_normalization(stats, {**stats, "mean": [1.0, 4.0]})
        samples = {
            "a": (
                np.array([[1, 2, 3], [3, 4, 5]], np.int32),
                np.array([[3, 7], [1, 11]], np.float32),
            ),
            "b": (np.array([[1, 2, 3]], np.int32), np.array([[5, 3]], np.float32)),
        }
        coords, clean = train._slat_batch(["a", "b"], samples.__getitem__, mean, std)
        self.assertEqual(coords.tolist(), [[0, 1, 2, 3], [0, 3, 4, 5], [1, 1, 2, 3]])
        self.assertEqual(clean.tolist(), [[1, 1], [0, 2], [2, 0]])
        noise = torch.full_like(clean, 3)
        xt, target = train._flow_pair(coords, clean, torch.tensor([0.0, 1.0]), noise)
        torch.testing.assert_close(xt[:2], clean[:2] + 1e-5 * noise[:2], atol=1e-7, rtol=0)
        torch.testing.assert_close(xt[2], noise[2])
        torch.testing.assert_close(target, (1 - 1e-5) * noise - clean, atol=1e-7, rtol=0)

    def test_category_prompts_and_branch_references(self):
        classes = preprocess.SYN
        data = {
            "name": [f"{c}/{c}" for c in classes],
            "classes": classes,
            "cls_pred": np.arange(len(classes)),
            "app": np.zeros((len(classes), 2)),
        }
        prompts, detail, runs = make_prompts(data, steer=True, beta=0.6)
        self.assertEqual(prompts["02691156"], "an airplane")
        self.assertEqual(prompts["03211117"], "a monitor")
        self.assertEqual(prompts["04530566"], "a boat")
        for uid in classes:
            self.assertEqual(prompts[uid], preprocess.category_prompt(uid))
            self.assertNotIn("ortho_to", detail[uid])
            branches = runs[uid]["branches"]
            self.assertEqual(branches[0], {**detail[uid], "ortho_to": 1})
            inference.validate_branches(branches)
            inference.validate_branches([detail[uid]])
        for ref in (True, 1.0, "1", -1, 0, 2):
            spec = {"branches": [{"alpha": 0, "ortho_to": ref}, {"alpha": 0}]}
            with (
                self.subTest(ref=ref),
                self.assertRaises(ValueError),
                inference.steer_text(None, spec),
            ):
                pass

    def test_appearance_seed_reuses_coords_and_null_preserves_rng(self):
        pipe = SimpleNamespace(
            sample_sparse_structure=lambda cond, count: torch.rand(1),
            decode_slat=lambda slat, formats: slat,
        )
        text = SimpleNamespace(
            get_cond=lambda prompts: {}, sample_slat=lambda cond, coords: torch.rand(1)
        )
        args = (pipe, text, torch.zeros(1, 3), "a car", None, 42)
        rng = torch.Generator().manual_seed(42)
        result, coords = inference.sample_mesh(*args)
        self.assertTrue(torch.equal(coords, torch.rand(1, generator=rng)))
        self.assertTrue(torch.equal(result, torch.rand(1, generator=rng)))
        with patch.object(pipe, "sample_sparse_structure", side_effect=AssertionError("resampled")):
            for seed in (0, 101, 102):
                sample, shared = inference.sample_mesh(*args, app_seed=seed, coords=coords)
                self.assertIs(shared, coords)
                self.assertTrue(torch.equal(sample, torch.rand(1, generator=rng.manual_seed(seed))))


class A11DataTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        annotations = self.root / "annotations"
        annotations.mkdir()
        self.annotation = annotations / "core_train_list.txt"
        self.annotation.write_text("02958343/a\n02958343/b\n02691156/c\n02691156/d\n")
        (annotations / "core_test_list.txt").write_text("02958343/held_out\n")

    def test_seeded_and_predefined_splits_exclude_test(self):
        args = SimpleNamespace(
            data_root=self.root,
            latents=self.root,
            annotation=self.annotation,
            train_list=None,
            val_list=None,
            val_fraction=0.5,
            seed=1,
        )
        for uid in ("a", "b", "c", "d", "held_out"):
            np.savez(self.root / f"{uid}.npz", coords=[[0, 0, 0]], feats=[[1.0]])
        train_ids, val_ids, categories = preprocess.slat_splits(args)
        self.assertEqual(preprocess.slat_splits(args), (train_ids, val_ids, categories))
        self.assertEqual(set(train_ids) | set(val_ids), set("abcd"))
        self.assertTrue(set(train_ids).isdisjoint(val_ids))
        for group in (train_ids, val_ids):
            self.assertCountEqual([categories[u] for u in group], ["02958343", "02691156"])
        args.train_list = self.root / "train.txt"
        args.val_list = self.root / "val.txt"
        args.train_list.write_text("d\na\n")
        args.val_list.write_text("b\n")
        self.assertEqual(preprocess.slat_splits(args)[:2], (["d", "a"], ["b"]))
        (self.root / "b.npz").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "b.npz"):
            preprocess.slat_splits(args)
        self.annotation.write_text(self.annotation.read_text() + "02958343/held_out\n")
        for invalid in ("", "a\n", "c\nc\n", "held_out\n", "unknown\n"):
            args.val_list.write_text(invalid)
            with self.subTest(val=invalid), self.assertRaises(ValueError):
                preprocess.slat_splits(args)

    def test_slat_shape_range_and_finiteness(self):
        path = self.root / "a.npz"
        coords, feats = [[0, 1, 63]], [[3, 7]]
        np.savez(path, coords=coords, feats=feats)
        indices, values = preprocess.load_slat(path, 2)
        np.testing.assert_array_equal(indices, coords)
        np.testing.assert_array_equal(values, feats)
        for c, f in (
            (coords, [[1.0, np.nan]]),
            (coords, [[1]]),
            (coords, feats * 2),
            ([[1, 2]], feats),
            ([[0, 1, 64]], feats),
            ([[0, -1, 1]], feats),
            ([[0, 0.1, 1]], feats),
            ([[0, np.inf, 0]], feats),
        ):
            np.savez(path, coords=c, feats=f)
            with self.subTest(coords=c, feats=f), self.assertRaises(ValueError):
                preprocess.load_slat(path, 2)

    def test_training_uses_paired_validation_and_retains_unimproved_baseline(self):
        flow = A11ModelTests.flow()
        null, prompt = torch.zeros(4), torch.ones(4)
        validation = []

        def forward(x, times, cond):
            attn = flow.blocks[0].cross_attn
            values = attn.to_kv(cond)[:, 3:]
            pred = attn.to_q(x.feats) + values[x.coords[:, 0].long()]
            if flow.training:
                self.assertTrue(torch.equal(cond, null[None]))  # 100% training dropout
            else:
                validation.append((times.clone(), x.feats.clone(), cond.clone()))
                pred = pred * 0  # All checkpoints tie the initial validation loss.
            return SimpleNamespace(feats=pred)

        flow.forward = forward
        sparse = SimpleNamespace(SparseTensor=SimpleNamespace)
        backend = (flow, sparse, {"02958343": prompt}, null, torch.zeros(3), torch.ones(3))
        args = SimpleNamespace(
            data_root=self.root,
            annotation=self.annotation,
            latents=self.root,
            train_list=self.root / "train.txt",
            val_list=self.root / "val.txt",
            out=self.root / "out",
            text_model="stub",
            steps=1,
            val_every=1,
            batch_size=1,
            accum=2,
            rank=2,
            alpha=4,
            ema=0.9,
            p_drop_txt=1.0,
            learning_rate=0.001,
            grad_ckpt=False,
            check=False,
            seed=1,
        )
        args.train_list.write_text("a\n")
        args.val_list.write_text("b\n")
        for uid in ("a", "b"):
            np.savez(self.root / f"{uid}.npz", coords=[[0, 0, 0]], feats=[[1, 2, 3]])
        with (
            patch.object(train, "_text_flow", return_value=backend),
            patch.object(torch.cuda, "max_memory_allocated", return_value=0),
            redirect_stdout(StringIO()),
        ):
            train.run_text_lora(args)
        self.assertTrue(torch.equal(validation[0][2], prompt[None]))
        self.assertTrue(torch.equal(validation[1][2], null[None]))
        for t, feats, _ in validation[1:]:
            self.assertTrue(torch.equal(t, validation[0][0]))
            self.assertTrue(torch.equal(feats, validation[0][1]))
        report = json.loads((args.out / "best.json").read_text())
        self.assertEqual(report["step"], 0)
        self.assertFalse(report["improved"])
        self.assertTrue((args.out / "lora_best.pt").is_file())
        with self.assertWarns(UserWarning):
            text = SimpleNamespace(models={"slat_flow_model": A11ModelTests.flow()})
            inference.load_text_weights(text, args.out / "ft_best.pt")

    def test_target_averages_objects_and_render_uses_strict_alpha_mask(self):
        self.annotation.write_text("02958343/a\n02958343/b\n")
        frames = self.root / "frames"
        for uid, row in (
            ("a", [[0, 30, 60], [235, 255, 255]]),
            ("b", [[0, 255, 255], [170, 170, 170]]),
            ("held_out", [[0, 0, 0]]),
        ):
            (frames / uid).mkdir(parents=True)
            Image.fromarray(np.array([row], np.uint8)).save(frames / uid / "0.png")
        self.assertAlmostEqual(preprocess.target_brightness(self.root, frames), (30 + 170) / 2)
        render = self.root / "render.png"
        Image.fromarray(np.array([[[255, 255, 255, 127], [0, 30, 60, 128]]], np.uint8)).save(render)
        self.assertEqual(evaluate.render_brightness(render), 30)
        with self.assertRaises(ValueError):
            evaluate.render_brightness(render, 128)

    def test_color_masks_and_mean_of_six_seed_distances(self):
        roots = [self.root / str(i) for i in range(4)]
        reference = self.root / "reference"
        (reference / "a").mkdir(parents=True)
        red = [255, 0, 0]
        Image.fromarray(np.array([[red, [255, 255, 255]]], np.uint8)).save(reference / "a/0.png")
        for i, folder in enumerate(roots):
            (folder / "a").mkdir(parents=True)
            rgb = red if i < 2 else [0, 0, 0]
            pixels = np.array([[[*rgb, 255], [0, 0, 255, 127]]], np.uint8)
            Image.fromarray(pixels).save(folder / "a/0.png")
        args = SimpleNamespace(
            pred_views=roots[0],
            gt_views=reference,
            appearance_views=roots,
            views=1,
            color_bins=16,
            alpha_threshold=127,
            stimulus_threshold=235,
        )
        result = evaluate.evaluate_color(args, [("02958343", "a")])
        lab = np.array([53.240794, 80.092460, 67.203197])  # sRGB red under D65
        self.assertAlmostEqual(result["saturation"], 1.0)
        self.assertAlmostEqual(result["chroma"], np.linalg.norm(lab[1:]), places=3)
        self.assertAlmostEqual(result["delta_e76"], 0.0)
        self.assertAlmostEqual(result["js_distance"], 0.0)
        self.assertEqual(result["by_category"]["02958343"]["objects"], 1)
        self.assertEqual(result["appearance"]["pairs"], 6)
        self.assertEqual(result["appearance"]["seeds"][2]["js_distance"], 1.0)
        self.assertAlmostEqual(result["appearance"]["std"]["saturation"], 0.5)
        self.assertAlmostEqual(result["seed_spread"], 4 * np.linalg.norm(lab) / 6, places=3)


class A12TextureTests(unittest.TestCase):
    def test_gain_is_cumulative_and_bounded(self):
        self.assertEqual(inference.next_gain(1, 100, 50, 0.2), (2, 2, 3))
        self.assertEqual(inference.next_gain(2, 100, 80, 0.2), (2.5, 2.5, 3))
        self.assertEqual(inference.next_gain(2, 100, 80, 0.5), (2, 2.5, 2))
        self.assertEqual(inference.next_gain(1, 100, 0, 0), (3, 100000, 3))
        for args in ((1, 0, 30, 1), (1, 30, -1, 1), (1, 30, 1, np.nan)):
            with self.assertRaises(ValueError):
                inference.next_gain(*args)

    def test_linear_gain_preserves_alpha_and_shared_buffer(self):
        from io import BytesIO

        pixels = np.array([[[128, 128, 64, 32], [255, 255, 255, 0]]], np.uint8)
        png = BytesIO()
        Image.fromarray(pixels).save(png, format="PNG")
        binary = bytearray(b"geometry" + png.getvalue())
        doc = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": len(binary)}],
            "bufferViews": [
                {"buffer": 0, "byteLength": 8},
                {"buffer": 0, "byteOffset": 8, "byteLength": len(binary) - 8},
            ],
            "images": [{"bufferView": 1, "mimeType": "image/png"}],
            "textures": [{"source": 0}],
            "materials": [
                {
                    "normalTexture": {"index": 0},
                    "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}},
                }
            ],
        }
        source_bytes = inference._glb_bytes(doc, binary)
        with TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "source.glb", Path(tmp) / "corrected.glb"
            source.write_bytes(source_bytes)
            self.assertAlmostEqual(inference.tex_p99(source), 0.21586050)
            inference.scale_glb(source, target, 1)
            self.assertEqual(target.read_bytes(), source_bytes)
            with self.assertRaises(ValueError):
                inference.scale_glb(source, source, 2)
            inference.scale_glb(source, target, 2.5)
            self.assertEqual(source.read_bytes(), source_bytes)
            scaled, data = inference._read_glb(target)
            self.assertEqual(data[: len(binary)], binary)
            material = scaled["materials"][0]
            self.assertEqual(material["normalTexture"], {"index": 0})
            index = material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            image = scaled["images"][scaled["textures"][index]["source"]]
            view = scaled["bufferViews"][image["bufferView"]]
            offset = view["byteOffset"]
            with Image.open(BytesIO(data[offset : offset + view["byteLength"]])) as texture:
                rgba = np.asarray(texture)
            np.testing.assert_array_equal(rgba[..., 3], pixels[..., 3])
            self.assertEqual(rgba[0, 0, :3].tolist(), [194, 194, 100])
            doc["materials"] = [{"pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.3, 0.6, 0.5]}}]
            source.write_bytes(inference._glb_bytes(doc, binary))
            self.assertAlmostEqual(inference.tex_p99(source, 50), 0.3)
            self.assertEqual(inference.scale_glb(source, target, 2), 0)
            scaled, data = inference._read_glb(target)
            factor = scaled["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
            self.assertEqual(factor, [0.4, 0.6, 1.0, 0.5])
            doc["materials"] = [{}]
            source.write_bytes(inference._glb_bytes(doc, binary))
            with self.assertRaises(ValueError):
                inference.tex_p99(source)


if __name__ == "__main__":
    unittest.main()
