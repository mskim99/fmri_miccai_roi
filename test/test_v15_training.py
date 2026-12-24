"""Verify the V15 entry point and exact mid-run restore, without real inputs or downloads."""

from __future__ import annotations

import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
import prism
from train import v15_train as engine
from train.v15_cli import options


class _Data:
    identity = "fixed"
    prototypes = torch.eye(2)
    masks = mean = sd = None

    def batch(self, pairs):
        idx = torch.tensor([i for _, i in pairs])
        return {
            "cond_tokens": idx[:, None, None].float().expand(-1, 2, 2),
            "cls": idx % 2,
            "app": torch.zeros(len(pairs), 2),
            "app_ok": torch.ones(len(pairs), dtype=torch.bool),
        }


class _Tiny(nn.Module):
    def __init__(self, variant, subjects, refs, masks):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(2))
        self.bank_t = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("bank_h", torch.zeros(len(subjects), len(refs)))
        self.register_buffer("match_h", torch.zeros_like(self.bank_h))
        self.register_buffer("bank_ok", torch.zeros_like(self.bank_h, dtype=torch.bool))
        self.masks = None

    def set_stats(self, *stats):
        pass

    def seed_bank(self, x, s, i):
        self.bank_ok[s, i] = True

    def update_bank(self, out, s, i):
        if not self.training or (i < 0).any():
            raise AssertionError("Only training may update the Bank")
        self.bank_h[s, i] += 1

    def forward(self, x, s, i, phase):
        if not self.training and not (i == -1).all():
            raise AssertionError("Validation used training keys")
        v = self.weight[None].expand(len(x), -1) + torch.rand_like(x)
        return dict(
            cond_tokens=v[:, None].expand(-1, 2, -1),
            sem_clip=v,
            app=v,
            subj_logit=v,
            w_max=v.mean(),
            w_ent=v.mean(),
            tau=self.bank_t,
        )


class TestTraining(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.cfg = self.root / "server.yaml"
        self.cfg.write_text(
            f"paths:\n  workspace: {self.root}\n  checkpoint: /missing/p10.pt\n"
            "method_cd:\n  subjects: [s1, s2]\n  steps: 999\n"
        )

    def args(self, variant):
        return options(
            [
                "v15",
                "--variant",
                variant,
                "--device",
                "cpu",
                "--steps",
                "4",
                "--bs",
                "2",
                "--accum",
                "2",
                "--save-every",
                "2",
                "--val-every",
                "2",
                "--log-every",
                "1",
            ],
            prism.Settings(self.cfg),
            prism,
        )

    def test_variants_dry_run_and_guards(self):
        for v in ("base", "a", "ab"):
            with contextlib.redirect_stdout(io.StringIO()) as log:
                prism.main(["--config", str(self.cfg), "--dry-run", "v15", "--variant", v])
            self.assertIn(f"v15{v}/roi_bank", log.getvalue())
            self.assertIn("10001..20000", log.getvalue())
            self.assertFalse(self.args(v).out.exists())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            prism.main(
                ["--config", str(self.cfg), "v15", "--variant", "a", "--base-checkpoint", "old.pt"]
            )
        self.assertEqual([engine.phase_of(self.args("ab"), i) for i in range(1, 5)], [1, 2, 3, 3])

    def test_resume_after_interruption(self):
        a = self.args("ab")
        refs = ["r1", "r2", "r3", "r4"]
        held = ["v"]
        data = _Data()
        frames = SimpleNamespace(
            masks=None,
            mean=None,
            sd=None,
            identity="fixed",
            batch=lambda pairs: torch.tensor([[s, i] for s, i in pairs]).float(),
        )

        def prepare(args, *_):
            args.bank_dir.mkdir(exist_ok=True)
            (args.bank_dir / "bank.json").touch()
            (args.out / "v15_prototypes.pt").touch()
            return frames

        def read():
            return torch.load(str(a.out / "state_latest.pt"), map_location="cpu", weights_only=True)

        with patch.multiple(
            engine,
            V15Model=_Tiny,
            Targets=lambda *_: data,
            validate_inputs=lambda *_: None,
            prepare_cache=prepare,
        ):
            engine.train(a, refs, held)
            full = read()
            with self.assertRaises(FileExistsError):
                engine.train(a, refs, held)
            a.out = self.root / "second"
            a.bank_dir = a.out / "roi_bank"
            save = engine.save_torch

            def stop(payload, dest):
                save(payload, dest)
                if dest.name == "state_latest.pt" and payload["step"] == 2:
                    raise InterruptedError()

            with patch.object(engine, "save_torch", stop), self.assertRaises(InterruptedError):
                engine.train(a, refs, held)
            self.assertEqual(read()["step"], 2)
            a.resume = True
            with self.assertRaises(ValueError):
                engine.check_run(a, list(reversed(refs)), held)
            engine.train(a, refs, held)
            end = read()
            self.assertEqual(end["step"], 4)
            self.assertEqual(end["sampler"]["drawn"], 16)
            for key, t in full["model"].items():
                self.assertTrue(torch.equal(t, end["model"][key]))
            with (a.out / "train_log.csv").open() as stream:
                self.assertEqual(
                    [int(x["step"]) for x in csv.DictReader(stream)], [1, 2, 2, 3, 4, 4]
                )
