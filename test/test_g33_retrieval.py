"""CPU coverage for independent fMRI retrieval and target isolation."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from train import g33_retrieval as g33


class FrozenViT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.inputs = []

    def forward(self, x):
        assert not self.training and not self.scale.requires_grad and not torch.is_grad_enabled()
        self.inputs.append(x.clone())
        return x.flatten(2)[:, :, :3] * self.scale


class G33RetrievalTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.ann = root / "annotations"
        self.ann.mkdir()
        (self.ann / "core_train_list.txt").write_text("cat/a\ncat/b\ncat/c\n")
        (self.ann / "core_test_list.txt").write_text("cat/x\n")
        self.refs = ["cat/a", "cat/b"]
        self.args = SimpleNamespace(
            data_root=root,
            subject="sub-0001",
            encoder=root / "vit.pt",
            encoder_config=None,
            bs=2,
            log_every=1,
            device="cpu",
            dino=root / "dino",
            neighbors=8,
            temperature=1.0,
        )
        self.args.dino.mkdir()
        self.targets = {"a": [3.0, 1.0, 0.0], "b": [0.0, 2.0, 1.0]}
        for uid, data in self.targets.items():
            np.save(self.args.dino / f"{uid}.npy", np.array([data], np.float16))

    def test_train_center_self_exclusion_holdout_and_order(self):
        queries = ["cat/b", "cat/x", "cat/a", "cat/c"]
        values = {"cat/a": 10, "cat/b": 8, "cat/c": -100, "cat/x": 12}

        def encode(args, keys):
            self.assertEqual(keys, ["cat/a", "cat/b", "cat/x", "cat/c"])
            return torch.tensor([[values[k], 0.0] for k in keys])

        with (
            patch.object(g33, "TOKEN_SHAPE", (1, 3)),
            patch.object(g33, "_descriptors", side_effect=encode) as loaded,
            patch.object(g33, "_read_dino", wraps=g33._read_dino) as reader,
        ):
            batches = list(g33.retrieve(self.args, self.refs, queries))
        loaded.assert_called_once()
        self.assertEqual([k for keys, _ in batches for k in keys], queries)
        # Neither test x nor held-out c contributes DINO or changes feature centering.
        actual = np.concatenate([array for _, array in batches])
        self.assertEqual(actual.dtype, np.float32)
        a, b = map(torch.tensor, self.targets.values())
        low, high = torch.tensor([-1.0, 1.0]).softmax(0)
        expected = torch.stack((a, a * high + b * low, b, a * low + b * high))
        np.testing.assert_allclose(actual[:, 0], F.layer_norm(expected, (3,)).numpy(), atol=1e-6)
        self.assertEqual(reader.call_count, 4)  # Two distinct targets in each batch.

    def test_full_shape_single_query_does_not_read_own_target(self):
        data = np.ones(g33.TOKEN_SHAPE, np.float16)
        data[:, 0] = -1
        np.save(self.args.dino / "b.npy", data)
        self.args.temperature = 1e-20
        with patch.object(g33, "_descriptors", return_value=torch.eye(2)):
            [(keys, output)] = g33.retrieve(self.args, self.refs, ["cat/a"])
        self.assertEqual(keys, ["cat/a"])
        self.assertEqual(output.shape, (1, 1374, 1024))
        self.assertTrue(np.isfinite(output).all())
        self.assertLess(output[0, 0, 0], 0)

    def test_frozen_features_and_masking(self):
        vit = FrozenViT()
        x = torch.tensor([[[0.0, 1.0], [3.0, 0.0]]]).expand(6, -1, -1)
        with (
            patch.object(g33, "_read_encoder", return_value=(vit, {})),
            patch.object(g33, "load_fmri", return_value=x) as read,
        ):
            rows = g33._descriptors(self.args, ["cat/a", "cat/b", "cat/x"])
        self.assertEqual(read.call_count, 3)
        self.assertEqual([len(z) for z in vit.inputs], [12, 6])
        torch.testing.assert_close(rows, torch.tensor([[0.0, -1.0, 1.0]]).expand(3, -1))

    def test_reject_unauthorized_references_and_overlap(self):
        with patch.object(g33, "_read_encoder") as load:
            for refs in (["cat/a"], ["cat/a", "cat/a"], ["cat/a", "cat/x"]):
                with self.assertRaisesRegex(ValueError, "core_train"):
                    list(g33.retrieve(self.args, refs, ["cat/b"]))
            (self.ann / "core_test_list.txt").write_text("other/a\n")
            with self.assertRaisesRegex(ValueError, "overlap"):
                list(g33.retrieve(self.args, self.refs, ["cat/b"]))
            load.assert_not_called()

    def test_reject_invalid_inputs(self):
        np.save(self.args.dino / "a.npy", np.full((1, 3), np.nan))
        with (
            patch.object(g33, "TOKEN_SHAPE", (1, 3)),
            patch.object(g33, "_descriptors", return_value=torch.eye(2)),
        ):
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                list(g33.retrieve(self.args, self.refs, ["cat/b"]))
            self.args.temperature = 0
            with self.assertRaisesRegex(ValueError, "temperature"):
                list(g33.retrieve(self.args, self.refs, ["cat/b"]))
