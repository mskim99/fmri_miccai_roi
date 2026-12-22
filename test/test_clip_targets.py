"""Exercise the real offline cache and split code with a tiny frozen CLIP stand-in."""

import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from PIL import Image

from preprocess import SYN
from train.clip_targets import load_clip, prepare_clip
from train.g33_feat import split_for_v4


class TinyTeacher(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.0))
        self.batches = []

    def encode_text(self, tokens):
        return tokens.float() * self.scale

    def encode_image(self, batch):
        if self.training or torch.is_grad_enabled() or self.scale.requires_grad:
            raise AssertionError("CLIP teacher must be frozen and in evaluation mode")
        self.batches.append(len(batch))
        return batch.flatten(1) * self.scale


class ClipTargetsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = a = SimpleNamespace(
            data_root=root,
            frames=root / "frames",
            out=root / "out",
            device="cpu",
            view=2,
            hold=1 / 3,
            clip_model="ViT-H-14",
            clip_pretrained="laion2b_s32b_b79k",
            clip_bs=4,
            log_every=5,
            resume=False,
        )
        self.train, self.val = split_for_v4("abcdef", a.hold)
        categories = [0, 0, 1, 1, 0, 2]
        colors = ["red", "lime", "blue", "blue", "blue", "lime"]
        keys = []
        for uid, category, color in zip(self.train + self.val, categories, colors):
            keys.append(f"{SYN[category]}/{uid}")
            folder = a.frames / uid
            folder.mkdir(parents=True)
            Image.new("RGBA", (4, 4), color).save(folder / "2.png")
        self.ann = root / "annotations"
        self.ann.mkdir()
        (self.ann / "core_train_list.txt").write_text("\n".join(reversed(keys)))
        # No image exists for the test UID. Touching it during preparation must fail.
        (self.ann / "core_test_list.txt").write_text(f"{SYN[0]}/test-id")
        self.model = TinyTeacher()

        def transform(image):
            self.assertEqual(image.mode, "RGB")
            return torch.tensor(image.getpixel((0, 0)), dtype=torch.float32).view(3, 1, 1)

        self.tokenizer = Mock(return_value=torch.arange(39).view(13, 3))
        self.clip = SimpleNamespace(
            create_model_and_transforms=Mock(return_value=(self.model, None, transform)),
            get_tokenizer=Mock(return_value=self.tokenizer),
        )
        self.modules = patch.dict(sys.modules, {"open_clip": self.clip})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        console = redirect_stdout(StringIO())
        console.__enter__()
        self.addCleanup(console.__exit__, None, None, None)

    def test_import_verified_v12_without_loading_teacher(self):
        a = self.args
        source = prepare_clip(a)
        original = source.read_bytes()
        a.reuse_clip = source
        a.out = a.out.with_name("v13")
        with patch.dict(sys.modules, {"open_clip": None}):
            imported = prepare_clip(a)
            self.assertFalse(imported.samefile(source))
            self.assertEqual(source.read_bytes(), original)
            self.assertTrue(
                torch.equal(
                    load_clip(imported, self.train, self.val)["text"],
                    load_clip(source, self.train, self.val)["text"],
                )
            )
            a.out = a.out.with_name("changed")
            a.hold = 0
            with self.assertRaisesRegex(ValueError, "Changed CLIP inputs"):
                prepare_clip(a)
            self.assertFalse(a.out.exists())

    def test_cached_frozen_teacher_train_centers_and_reordering(self):
        a = self.args
        path = prepare_clip(a)
        self.assertEqual(path, a.out / "clip" / "targets.pt")
        self.assertEqual(list(path.parent.iterdir()), [path])
        self.clip.create_model_and_transforms.assert_called_once_with(
            a.clip_model, pretrained=a.clip_pretrained
        )
        self.assertEqual(self.tokenizer.call_count, 1)
        self.assertEqual(self.tokenizer.call_args.args[0][0], "a 3D object of airplane")
        self.assertEqual(self.model.batches, [4, 2])
        with patch.dict(sys.modules, {"open_clip": None}):
            self.assertEqual(prepare_clip(a), path)
            a.resume = True
            self.assertEqual(prepare_clip(a), path)
            z = load_clip(path, self.train[::-1], self.val)
        self.assertEqual(z["uids"], self.train[::-1] + self.val)
        self.assertEqual(z["classes"], SYN)
        self.assertEqual(z["labels"].tolist(), [1, 1, 0, 0, 0, 2])
        self.assertEqual(z["labels"].dtype, torch.long)
        self.assertEqual(z["app_valid"].dtype, torch.bool)
        self.assertEqual(z["app_valid"].tolist(), [False, False, True, True, True, False])
        self.assertEqual(z["text"].shape, (13, 3))
        torch.testing.assert_close(z["text"].norm(dim=1), torch.ones(13))
        self.assertEqual(z["appearance"].device.type, "cpu")
        target = torch.tensor(
            [[0, 0, 0], [0, 0, 0], [-0.5, 0.5, 0], [0.5, -0.5, 0], [-0.5, -0.5, 1], [0, 0, 0]]
        )
        torch.testing.assert_close(z["appearance"], target)
        # A validation-only class and a constant training class have no valid residual.
        with self.assertRaisesRegex(ValueError, "split"):
            load_clip(path, self.train + self.val, [])
        with self.assertRaisesRegex(ValueError, "split"):
            load_clip(path, self.train[:-1] + self.train[:1], self.val)

    def test_cache_identity_includes_local_weights_and_frame_content(self):
        a = self.args
        weights = a.data_root / "clip.pt"
        weights.write_bytes(b"one")
        a.clip_pretrained = str(weights)
        path = prepare_clip(a)
        weights.write_bytes(b"two")
        with self.assertRaisesRegex(ValueError, "weights_hash"):
            prepare_clip(a)
        weights.write_bytes(b"one")
        Image.new("RGB", (4, 4), "black").save(a.frames / self.val[0] / "2.png")
        with self.assertRaisesRegex(ValueError, "frames_hash"):
            prepare_clip(a)
        self.assertEqual(self.clip.create_model_and_transforms.call_count, 1)
        self.assertEqual(load_clip(path, self.train, self.val)["uids"], self.train + self.val)

    def test_reject_overlapping_test_uids_before_model_load(self):
        (self.ann / "core_test_list.txt").write_text(f"{SYN[1]}/{self.val[0]}")
        with self.assertRaisesRegex(ValueError, "overlap"):
            prepare_clip(self.args)
        self.clip.create_model_and_transforms.assert_not_called()

    def test_invalid_embeddings_never_published_or_reused(self):
        for method, bad in (
            ("encode_text", torch.full((13, 3), torch.nan)),
            ("encode_image", torch.zeros(4, 3)),
            ("encode_image", torch.full((4, 3), torch.inf)),
            ("encode_image", torch.ones(4, 4)),
        ):
            with self.subTest(method=method), patch.object(self.model, method, return_value=bad):
                with self.assertRaises(ValueError):
                    prepare_clip(self.args)
                self.assertFalse((self.args.out / "clip/targets.pt").exists())
        path = prepare_clip(self.args)
        payload = torch.load(path, weights_only=True)
        payload["images"][0].neg_()  # Finite and normalized, but no longer the saved feature.
        torch.save(payload, path)
        with self.assertRaisesRegex(ValueError, "integrity"):
            load_clip(path, self.train, self.val)
        payload["text"][0, 0] = torch.nan
        torch.save(payload, path)
        with self.assertRaisesRegex(ValueError, "vectors"):
            prepare_clip(self.args)

    def test_v143_offline_cache_checks_model_split_and_view(self):
        a = self.args
        cached = prepare_clip(a)
        original = cached.read_bytes()
        a.frames.rename(a.frames.with_name("offline"))
        a.variant, a.reuse_clip, a.out = "v143", cached, a.out.with_name("v143")
        with patch.dict(sys.modules, {"open_clip": None}):
            path = prepare_clip(a)
            self.assertEqual(load_clip(path, self.train, self.val)["uids"], self.train + self.val)
            self.assertEqual(cached.read_bytes(), original)
            for name, invalid in (("clip_model", "changed"), ("view", 4), ("hold", 0)):
                with self.subTest(name=name), patch.object(a, name, invalid):
                    with self.assertRaisesRegex(ValueError, "Changed CLIP inputs"):
                        prepare_clip(a)
            a.variant = "c"
            with self.assertRaisesRegex(FileNotFoundError, "Missing CLIP target image"):
                prepare_clip(a)

    def test_no_holdout_and_singleton(self):
        self.args.hold = 0
        path = prepare_clip(self.args)
        z = load_clip(path, list("abcdef"), [])
        single = z["uids"].index(self.val[1])
        self.assertFalse(z["app_valid"][single])
        self.assertTrue(torch.equal(z["appearance"][single], torch.zeros(3)))
        self.assertTrue(torch.isfinite(z["appearance"]).all())
