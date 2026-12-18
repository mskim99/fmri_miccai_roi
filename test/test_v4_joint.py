"""Train and resume the ROI decoder with a minimal CPU flow and real token shapes."""

import csv
import math
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from test.test_v4_train import TinyFlow, load
from train import v4_train as v4
from train.run_io import fingerprint
from train.v4_decoder import ROITokenDecoder


class JointFlow(TinyFlow):
    def forward(self, x, times, cond):
        self.seen = cond.detach()
        return super().forward(x, times, cond[..., :2])


class V4JointTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.args = args = SimpleNamespace(
            data_root=root,
            tokens=root / "dino",
            profiles=root / "profiles",
            z=root / "z",
            out=root / "v4",
            subject="sub-0001",
            trellis_repo=None,
            model="microsoft/TRELLIS-image-large",
            steps=2,
            bs=1,
            accum=1,
            lr=0.01,
            rank=2,
            alpha=4,
            tok_noise=0.36,
            p_uncond=0.1,
            seed=10,
            hold=0.25,
            val_every=2,
            log_every=1,
            save_every=1,
            grad_ckpt=True,
            resume=False,
            device="cpu",
            decoder_width=16,
            decoder_lr=0.001,
            sem_weight=1.0,
            app_weight=0.5,
            g33_hash="f" * 64,
        )
        ann = root / "annotations"
        for folder in (ann, args.tokens, args.z, args.profiles):
            folder.mkdir()
        uids = "badc"
        (ann / "core_train_list.txt").write_text("".join(f"cat/{uid}\n" for uid in uids))
        (ann / "core_test_list.txt").write_text("cat/held_test\n")
        train, _ = v4.split_for_v4(uids, args.hold)
        args.refs = [f"cat/{uid}" for uid in uids if uid in train]
        rng = np.random.default_rng(1)
        for uid in uids:
            for folder, shape in (
                (args.tokens, v4.TOKEN_SHAPE),
                (args.z, v4.LATENT_SHAPE),
                (args.profiles, (6, len(args.refs))),
            ):
                data = rng.standard_normal(shape, dtype=np.float32)
                np.save(
                    folder / f"{uid}.npy",
                    data.astype(np.float16) if folder == args.tokens else data,
                )

    def fit(self, **updates):
        args = SimpleNamespace(**{**vars(self.args), **updates})
        log = StringIO()
        with (
            patch.object(v4, "_load_flow", side_effect=lambda _: JointFlow()),
            redirect_stdout(log),
        ):
            v4.train_v4(args)
        return log.getvalue()

    def test_conditions_come_from_profiles_and_flow_backpropagates(self):
        args = self.args
        args.tok_noise = args.p_uncond = 0
        flow = JointFlow()
        decoder = ROITokenDecoder(len(args.refs), args.decoder_width)
        target, _, profiles = v4._batch(args, ["a"])
        parts = v4._losses(flow, decoder, args, ["a"])
        self.assertFalse(torch.equal(flow.seen, target))
        torch.testing.assert_close(flow.seen, decoder(profiles))
        parts["flow"].backward()
        grad = decoder.semantic_branch.project.weight.grad
        self.assertGreater(grad.norm().item(), 0)
        args.p_uncond = 1
        dropped = v4._losses(flow, decoder, args, ["a"])
        self.assertEqual(flow.seen.count_nonzero().item(), 0)
        for key in ("semantic", "appearance"):
            torch.testing.assert_close(dropped[key], parts[key])

    def test_joint_export_metrics_and_resume(self):
        args = self.args
        log = self.fit()
        for name in ("flow", "semantic", "appearance", "decoder_grad_norm"):
            self.assertIn(f"{name}=", log)
        with (args.out / "train_log.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["step"] for row in rows], ["0", "1", "2"])
        row = {k: float(v) for k, v in rows[-1].items()}
        self.assertTrue(all(math.isfinite(v) for v in row.values()))
        for key in ("grad_norm", "decoder_grad_norm"):
            self.assertGreater(row[key], 0)
        for prefix in ("", "val_"):
            self.assertAlmostEqual(
                row[prefix + "loss"],
                row[prefix + "flow"]
                + args.sem_weight * row[prefix + "semantic"]
                + args.app_weight * row[prefix + "appearance"],
                places=5,
            )
        self.assertEqual(row["decoder_lr"], args.decoder_lr)
        state = load(args.out / "state_latest.pt")
        for step in (1, 2):
            dec = load(args.out / f"decoder_{step}.pt")
            self.assertEqual(dec["format"], "g33-roi-decoder-v1")
            self.assertEqual(dec["subject"], args.subject)
            self.assertEqual(dec["refs"], args.refs)
            self.assertEqual(dec["g33_hash"], args.g33_hash)
            self.assertEqual(dec["step"], step)
            self.assertEqual(dec["width"], args.decoder_width)
            self.assertEqual(dec["ft_hash"], fingerprint([args.out / f"ft_{step}.pt"]))
        torch.testing.assert_close(state["decoder"], dec["model"], rtol=0, atol=0)
        intermediate = load(args.out / "decoder_1.pt")["model"]
        for branch in ("semantic_branch", "appearance_branch"):
            name = f"{branch}.project.weight"
            self.assertFalse(torch.equal(intermediate[name], dec["model"][name]))

        resumed = args.out.parent / "resumed"
        self.fit(out=resumed, steps=1)
        self.fit(out=resumed, resume=True)
        for name in ("ft_2.pt", "lora_2.pt"):
            torch.testing.assert_close(load(args.out / name), load(resumed / name), rtol=0, atol=0)
        export = resumed / "decoder_2.pt"
        torch.testing.assert_close(dec["model"], load(export)["model"], rtol=0, atol=0)
        export.unlink()
        self.fit(out=resumed, resume=True)
        restored = load(export)
        torch.testing.assert_close(dec["model"], restored["model"], rtol=0, atol=0)
        self.assertEqual(restored["ft_hash"], fingerprint([resumed / "ft_2.pt"]))
        with patch.object(v4, "_load_flow") as loader, redirect_stdout(StringIO()):
            self.assertEqual(
                v4.train_v4(SimpleNamespace(**{**vars(args), "out": resumed, "resume": True})),
                resumed / "ft_2.pt",
            )
            loader.assert_not_called()
        with self.assertRaisesRegex(ValueError, "settings"):
            self.fit(out=resumed, resume=True, g33_hash="b" * 64)

    def test_reject_incompatible_roi_inputs(self):
        with self.assertRaisesRegex(ValueError, "reference order"):
            self.fit(refs=self.args.refs[::-1])
        np.save(self.args.profiles / "a.npy", np.full((6, 3), np.nan, np.float32))
        with self.assertRaisesRegex(ValueError, "finite"):
            self.fit()
