"""Independent token cache and TorchScript tests on CPU."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from train.g33_external import read_tokens, scripted


class ConditionModel(torch.nn.Module):
    def forward(self, x):
        # Verify both the selected frames and their order, and require eval mode.
        values = x[:, 0, 0, 0] * 10 + x[:, -1, 0, 0]
        if self.training:
            values = torch.zeros_like(values)
        return values[:, None, None].expand(-1, 1374, 1024)


class ConditionDict(ConditionModel):
    def forward(self, x):
        return {"cond_tokens": x.mean(dim=(1, 2, 3))[:, None, None].expand(-1, 1374, 1024)}


class UnexpectedDict(torch.nn.Module):
    def forward(self, x):
        return {"unused": x}


class Nonfinite(torch.nn.Module):
    def forward(self, x):
        return (x[:, :1, :1, 0] * float("nan")).expand(-1, 1374, 1024)


class G33ExternalTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.args = SimpleNamespace(bs=2, subject="sub-0007", tokens_root=self.root / "input")
        self.keys = ["cat/c", "cat/a", "cat/b"]

    def token_path(self, split, uid):
        folder = self.args.tokens_root / self.args.subject / split / "tokens"
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{uid}.npy"

    def test_token_cache_needs_only_selected_split_and_subject(self):
        for i, key in enumerate(self.keys):
            uid = key.split("/")[1]
            np.save(self.token_path("train", uid), np.full((1374, 1024), i + 5, np.float16))
            self.token_path("test", uid).write_bytes(b"unrelated invalid file")
        self.token_path("train", "extra").write_bytes(b"not selected")
        batches = list(read_tokens(self.args, "train", self.keys))
        self.assertEqual([keys for keys, _ in batches], [self.keys[:2], self.keys[2:]])
        self.assertEqual([arr.shape for _, arr in batches], [(2, 1374, 1024), (1, 1374, 1024)])
        self.assertEqual([a[0, 0] for _, arr in batches for a in arr], [5, 6, 7])

    def test_missing_and_invalid_cached_arrays(self):
        def one():
            return next(read_tokens(self.args, "test", self.keys[:1]))

        with self.assertRaises(FileNotFoundError):
            one()
        path = self.token_path("test", "c")
        path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "c.npy"):
            one()
        for token in (np.zeros(8), np.zeros((1374, 1024), np.int8), np.full((1374, 1024), np.nan)):
            np.save(path, token)
            with self.assertRaisesRegex(ValueError, "c.npy"):
                one()
        with self.assertRaises(ValueError):
            next(read_tokens(self.args, "other", self.keys))
        with self.assertRaises(ValueError):
            next(read_tokens(self.args, "train", ["../bad"]))

    def prepare_scans(self):
        args = self.args
        args.data_root = self.root / "scan"
        args.device = "cpu"
        args.model_path = self.root / "condition.ts"
        folder = args.data_root / args.subject / "npy_data"
        (folder / "cat").mkdir(parents=True)
        for i, key in enumerate(self.keys):
            frames = np.arange(9, dtype=np.float32) + i
            np.save(folder / f"{key}.npy", np.broadcast_to(frames[:, None, None], (9, 256, 256)))
        return folder

    def test_script_uses_raw_fmri_in_eval_mode_and_supports_dict(self):
        self.prepare_scans()
        for model, expected in (
            (ConditionModel(), [27, 38, 49]),
            (ConditionDict(), [4.5, 5.5, 6.5]),
        ):
            torch.jit.script(model).save(str(self.args.model_path))
            batches = list(scripted(self.args, self.keys))
            self.assertEqual([keys for keys, _ in batches], [self.keys[:2], self.keys[2:]])
            self.assertEqual([a[0, 0] for _, arr in batches for a in arr], expected)

    def test_missing_script_bad_output_and_bad_input(self):
        folder = self.prepare_scans()
        with self.assertRaises(FileNotFoundError):
            next(scripted(self.args, self.keys))
        self.args.model_path.write_bytes(b"no model")
        with self.assertRaisesRegex(ValueError, "TorchScript"):
            next(scripted(self.args, self.keys))
        for model in (torch.nn.Identity(), UnexpectedDict(), Nonfinite()):
            torch.jit.script(model).save(str(self.args.model_path))
            with self.assertRaisesRegex(ValueError, "cond_tokens"):
                next(scripted(self.args, self.keys))
        np.save(folder / "cat/c.npy", np.full((8, 256, 256), np.nan))
        with self.assertRaisesRegex(ValueError, "Non-finite fMRI"):
            next(scripted(self.args, self.keys))
