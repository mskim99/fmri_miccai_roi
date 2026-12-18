"""CPU checks for real V4 training and resume logic with a tiny structure flow."""

import csv
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn

from inference import load_structure_weights
from train import v4_train as v4


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross_attn = nn.Module()
        self.cross_attn.to_q = nn.Linear(2, 2)
        self.cross_attn.to_kv = nn.Linear(2, 4)
        self.norm2 = nn.LayerNorm(2)

    def forward(self, x, cond):
        q = self.cross_attn.to_q(x)
        _, v = self.cross_attn.to_kv(cond).chunk(2, dim=-1)
        return q * v


class TinyFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([TinyBlock()])

    def convert_to_fp32(self):
        self.float()

    def forward(self, x, times, cond):
        data = torch.stack((x.flatten(1).mean(-1), times / 1000), dim=1)
        y = self.blocks[0](data, cond.mean(1))
        return y.mean(1).view(-1, 1, 1, 1, 1).expand_as(x)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


class V4TrainingTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.args = SimpleNamespace(
            data_root=root,
            tokens=root / "train/tokens",
            z=root / "z",
            out=root / "v4",
            subject="sub-0001",
            trellis_repo=None,
            model="microsoft/TRELLIS-image-large",
            steps=3,
            bs=2,
            accum=2,
            lr=0.01,
            rank=2,
            alpha=4,
            tok_noise=0.36,
            p_uncond=0.1,
            seed=10,
            hold=0.2,
            val_every=2,
            log_every=5,
            save_every=2,
            grad_ckpt=True,
            resume=False,
            device="cpu",
        )
        self.args.tokens.mkdir(parents=True)
        self.args.z.mkdir()
        self.annotations = root / "annotations"
        self.annotations.mkdir()
        (self.annotations / "core_train_list.txt").write_text(
            "".join(f"cat/u{i}\n" for i in range(9))
        )
        (self.annotations / "core_test_list.txt").write_text("cat/test_only\n")
        patcher = patch.multiple(v4, TOKEN_SHAPE=(4, 2), LATENT_SHAPE=(1, 2, 2, 2))
        patcher.start()
        self.addCleanup(patcher.stop)
        for i in range(9):
            np.save(self.args.tokens / f"u{i}.npy", np.full(v4.TOKEN_SHAPE, 0.2 * i, np.float16))
            np.save(self.args.z / f"u{i}.npy", np.full(v4.LATENT_SHAPE, 0.1 * i, np.float32))
        # Extra files, including test pairs, must not enter training or validation.
        for folder in (self.args.tokens, self.args.z):
            (folder / "test_only.npy").write_bytes(b"must not read")

    def fit(self, **updates):
        args = SimpleNamespace(**{**vars(self.args), **updates})
        log = StringIO()
        flows = []

        def load_model(_):
            flows.append(TinyFlow())
            return flows[-1]

        with patch.object(v4, "_load_flow", load_model), redirect_stdout(log):
            path = v4.train_v4(args)
        self.assertEqual(path, args.out / f"ft_{args.steps}.pt")
        return flows, log.getvalue()

    def test_velocity_objective(self):
        clean = torch.ones(2, 1, 2, 2, 2)
        noise = torch.full_like(clean, 3)
        times = torch.tensor([0.0, 1.0])
        cond = torch.ones(2, 4, 2)
        flow = Mock(return_value=torch.zeros_like(clean))
        loss = v4._flow_loss(flow, clean, cond, times, noise)
        noisy, t, c = flow.call_args.args
        torch.testing.assert_close(noisy[0], clean[0] + 1e-5 * noise[0])
        torch.testing.assert_close(noisy[1], noise[1])
        torch.testing.assert_close(t, times * 1000)
        self.assertIs(c, cond)
        self.assertAlmostEqual(loss.item(), (3 * (1 - 1e-5) - 1) ** 2, places=5)

    def test_merged_export_metrics_and_no_key_update(self):
        (flow,), log = self.fit()
        out = self.args.out
        self.assertIn("loss=", log)
        self.assertIn("val_loss=", log)
        with (out / "train_log.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(r["step"]) for r in rows], [0, 1, 2, 3])
        self.assertTrue(all(np.isfinite(float(r["loss"])) for r in rows[1:]))
        self.assertEqual([bool(r["val_loss"]) for r in rows], [True, False, True, True])
        self.assertEqual(len(json.loads((out / "val_uids.json").read_text())), 2)
        self.assertTrue((out / "ft_2.pt").exists() and (out / "lora_2.pt").exists())
        factors = load(out / "lora_3.pt")
        trainable = {f"fm.{k}" for k, p in flow.named_parameters() if p.requires_grad}
        self.assertEqual(set(factors), trainable)
        self.assertEqual(len(factors), 4)
        self.assertTrue(all("lora_" in name for name in factors))
        torch.manual_seed(self.args.seed)
        merged = TinyFlow()
        attn = merged.blocks[0].cross_attn
        original_q, original_kv = attn.to_q.weight.clone(), attn.to_kv.weight.clone()
        pipe = SimpleNamespace(models={"sparse_structure_flow_model": merged})
        load_structure_weights(pipe, out / "ft_3.pt")
        torch.testing.assert_close(attn.to_kv.weight[:2], original_kv[:2], rtol=0, atol=0)
        self.assertFalse(torch.equal(attn.to_kv.weight[2:], original_kv[2:]))
        self.assertFalse(torch.equal(attn.to_q.weight, original_q))
        data = (torch.randn(2, 1, 2, 2, 2), torch.rand(2), torch.randn(2, 4, 2))
        with torch.no_grad():
            torch.testing.assert_close(flow(*data), merged(*data))

    def test_exact_resume_with_noise_dropout_and_partial_permutation(self):
        out = self.args.out
        self.fit(out=out.parent / "continuous")
        self.fit(steps=1, resume=True)
        self.assertTrue(load(out / "state_latest.pt")["remaining"])
        with (out / "train_log.csv").open("a") as stream:
            stream.write("2,stale\n")
        self.fit(resume=True)
        self.assertNotIn("stale", (out / "train_log.csv").read_text())
        for name in ("ft_3.pt", "lora_3.pt"):
            expected = load(out.parent / "continuous" / name)
            actual = load(out / name)
            self.assertEqual(set(actual), set(expected))
            for key, value in actual.items():
                torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
        self.assertFalse(self.fit(resume=True)[0])
        (out / "ft_3.pt").unlink()
        self.fit(resume=True)
        self.assertTrue((out / "ft_3.pt").exists())
        with self.assertRaisesRegex(ValueError, "settings"):
            self.fit(resume=True, subject="sub-0002")
        with self.assertRaises(FileExistsError):
            self.fit()

    def test_no_holdout_and_final_only(self):
        self.fit(hold=0, grad_ckpt=False, save_every=0, p_uncond=1.0, tok_noise=0)
        out = self.args.out
        self.assertFalse((out / "ft_2.pt").exists())
        self.assertTrue((out / "ft_3.pt").exists())
        self.assertEqual(json.loads((out / "val_uids.json").read_text()), [])
        with (out / "train_log.csv").open() as stream:
            self.assertTrue(all(not r["val_loss"] for r in csv.DictReader(stream)))

    def test_controls_and_split_guard(self):
        for values in (
            {"rank": 0},
            {"hold": 1},
            {"log_every": 0},
            {"accum": 0},
            {"val_every": 0},
            {"save_every": -1},
            {"p_uncond": 2},
            {"tok_noise": -1},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.fit(**values)
        (self.annotations / "core_test_list.txt").write_text("cat/u0\n")
        with self.assertRaisesRegex(ValueError, "test UID"):
            self.fit()

    def test_reject_bad_or_missing_inputs_before_loading_trellis(self):
        token = self.args.tokens / "u1.npy"
        latent = self.args.z / "u0.npy"
        with patch.object(v4, "_load_flow") as loader, redirect_stdout(StringIO()):
            np.save(token, np.zeros((1, 2), np.float16))
            with self.assertRaisesRegex(ValueError, "u1.npy"):
                v4.train_v4(self.args)
            np.save(latent, np.full(v4.LATENT_SHAPE, np.nan, np.float32))
            with self.assertRaisesRegex(ValueError, "u0.npy"):
                v4.train_v4(self.args)
            latent.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "u0.npy"):
                v4.train_v4(self.args)
            loader.assert_not_called()

    def test_structure_model_prefix(self):
        models = SimpleNamespace(from_pretrained=Mock(side_effect=lambda _: TinyFlow()))
        with (
            patch("inference._trellis_class") as setup,
            patch.dict("sys.modules", trellis=SimpleNamespace(models=models)),
            redirect_stdout(StringIO()),
        ):
            for model in (self.args.model, str(self.args.data_root) + "/"):
                self.args.model = model
                flow = v4._load_flow(self.args)
                setup.assert_called_with(self.args)
                models.from_pretrained.assert_called_with(
                    model.rstrip("/") + "/ckpts/ss_flow_img_dit_L_16l8_fp16"
                )
                self.assertFalse(flow.use_fp16)
                self.assertEqual(flow.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
