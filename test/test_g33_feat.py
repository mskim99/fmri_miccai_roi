"""Independent extraction CLI, source routing and contamination checks."""

import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf

import prism
from train import g33_feat, g33_inputs, pipeline


class Scripted(torch.nn.Module):
    def forward(self, x):
        return x[:, 0, :1, :1].expand(-1, 1374, 1024)


class G33Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.data = root / "fMRI-Shape"
        self.ann = self.data / "annotations"
        self.ann.mkdir(parents=True)
        (self.ann / "core_train_list.txt").write_text("cat/a\ncat/b\ncat/c\n")
        (self.ann / "core_test_list.txt").write_text("cat/x\n")
        self.sub = "sub-0008"
        self.config = root / "g33.yaml"
        self.config.write_text(
            f"paths:\n  workspace: {root}\n  checkpoint: null\nv4:\n  subjects: [{self.sub}]\n"
        )
        self.opts = ["--config", str(self.config)]
        self.out = root / "outputs/g33_v4_a12_roi"
        self.cache = self.out / self.sub / "g33"
        self.incoming = root / "input"
        self.token_opts = ["--tokens-root", str(self.incoming)]

    def prepare_tokens(self):
        for i, uid in enumerate("abcx"):
            split = "test" if uid == "x" else "train"
            folder = self.incoming / self.sub / split / "tokens"
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder / f"{uid}.npy", np.full(g33_feat.TOKEN_SHAPE, i, np.float16))

    def run_cli(self, *opts):
        with redirect_stdout(StringIO()) as stream:
            prism.main([*self.opts, *opts])
        return stream.getvalue()

    def test_import_requires_no_scans_or_model_and_repairs_corruption(self):
        self.prepare_tokens()
        with patch("torch.load", side_effect=AssertionError("no weights needed")):
            self.run_cli("g33-v4-a12", "--to-stage", "g33", *self.token_opts)
            x = self.cache / "test/tokens/x.npy"
            self.assertEqual(float(np.load(x)[0, 0]), 3)
            x.write_bytes(b"broken")
            clean = self.cache / "train/tokens/b.npy"
            old_time = clean.stat().st_mtime_ns
            self.run_cli("g33", "--resume", *self.token_opts)
            self.assertEqual(clean.stat().st_mtime_ns, old_time)
            self.assertEqual(float(np.load(x)[0, 0]), 3)
            self.assertEqual(
                json.loads((self.cache / "manifest.json").read_text())["source"], "tokens"
            )
            np.save(
                self.incoming / self.sub / "test/tokens/x.npy",
                np.ones(g33_feat.TOKEN_SHAPE, np.float16),
            )
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                self.run_cli("g33", "--resume", *self.token_opts)

    def test_torchscript_model_without_any_trained_stage(self):
        model = torch.jit.script(Scripted())
        model.save(str(self.root / f"{self.sub}.ts"))
        folder = self.data / self.sub / "npy_data/cat"
        folder.mkdir(parents=True)
        for uid in "abcx":
            np.save(folder / f"{uid}.npy", np.full((8, 256, 256), 9.5, np.float32))
        self.run_cli("g33", "--device", "cpu", "--g33-model", str(self.root / "{subject}.ts"))
        self.assertEqual(float(np.load(self.cache / "test/tokens/x.npy")[0, 0]), 9.5)

    def test_legacy_checkpoint_and_training_config_are_not_inputs(self):
        cfg = OmegaConf.load(self.config)
        cfg.training = {"subjects": [], "stages": None}
        cfg.use_environment = True
        cfg.paths.checkpoint = "${not.provided}"
        OmegaConf.save(cfg, self.config)
        with patch.dict(os.environ, CKPT="/bad/file", SUBS="other"):
            job = json.loads(self.run_cli("g33-v4-a12", "--dry-run"))
        self.assertEqual(job["subs"], [self.sub])
        self.assertNotIn("ckpt", job)
        self.assertNotIn("--ckpt", str(job["jobs"]))
        self.assertNotIn("/bad/file", str(job))
        self.assertNotIn("other", str(job))
        self.assertNotIn("s3/", str(job))
        self.assertNotIn("p10/", str(job))

    def test_holdout_excluded_from_dino_and_preparation(self):
        args = SimpleNamespace(
            data_root=self.data, hold=0.3, source="retrieval", dino=self.root / "dino", device="cpu"
        )
        _, refs = g33_feat.input_lists(args)
        train, val = g33_feat.split_for_v4("abc", args.hold)
        self.assertEqual(refs, ["cat/" + u for u in train])
        self.assertEqual(len(val), 1)
        cfg = prism.Settings(self.config, independent=True)
        frames = Path(cfg.config.paths.gt_views)
        args.dino.mkdir()
        np.save(args.dino / (train[0] + ".npy"), np.ones(2))
        image = frames / train[1] / "0.png"
        image.parent.mkdir(parents=True)
        Image.new("RGB", (8, 8), "red").save(image)

        def invoke(job, config, *, gpu):
            self.assertEqual(job[0], "dino")
            names = job[job.index("--uid-list") + 1]
            self.assertEqual(names.read_text().split(), train[1:])
            np.save(args.dino / (train[1] + ".npy"), np.ones(2))

        g33_inputs._training_dino(args, cfg, refs, invoke)
        self.assertFalse((args.dino / "x.npy").exists())
        self.assertFalse((args.dino / (val[0] + ".npy")).exists())

    def test_cache_guards(self):
        self.cache.mkdir(parents=True)
        path = self.cache / "manifest.json"
        path.write_text('{"checkpoint":"old"}')
        with self.assertRaisesRegex(ValueError, "Different G33"):
            pipeline._check_source(self.cache)
        path.write_text('{"format":"g33-independent-v1","source":"retrieval","hold":0.2}')
        with self.assertRaisesRegex(ValueError, "hold"):
            pipeline._check_source(self.cache, 0.1)
        (self.ann / "core_test_list.txt").write_text("foreign/b\n")
        with self.assertRaisesRegex(ValueError, "overlap"):
            g33_feat.input_lists(SimpleNamespace(data_root=self.data, source="tokens"))

    def test_failed_save_preserves_existing_token(self):
        path = self.root / "out.npy"
        path.write_bytes(b"original")
        with patch("numpy.save", side_effect=OSError), self.assertRaises(OSError):
            g33_feat._save_token(path, np.ones(2))
        self.assertEqual(path.read_bytes(), b"original")
