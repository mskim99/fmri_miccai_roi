"""Offline checks for DINO target extraction, image-conditioned generation and A12."""

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import evaluate
import inference
from preprocess import SYN
from train import generation
from train.g33_feat import TOKEN_SHAPE, split_for_v4


def sample_glb():
    doc = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": 8}],
        "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.2, 0.3, 1.0]}}],
    }
    return generation._glb_bytes(doc, bytearray(b"geometry"))


class GenerationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_dino_uses_requested_training_uids_without_trellis(self):
        class Encoder(torch.nn.Module):
            def forward(self, batch, *, is_training):
                self.seen = batch.shape, is_training, torch.is_grad_enabled()
                x = torch.arange(1024, dtype=torch.float32).expand(1, 1374, -1)
                return {"x_prenorm": x}

        args = SimpleNamespace(
            frames=self.root / "frames",
            out=self.root / "targets",
            device="cpu",
            limit=0,
            view=0,
            thr=235,
            uid_list=self.root / "train.txt",
        )
        args.uid_list.write_text("one\n")
        pixels = np.full((32, 32, 3), 255, np.uint8)
        pixels[4:26, 12:28] = 64
        for uid in ("one", "held"):
            frame = args.frames / uid / "0.png"
            frame.parent.mkdir(parents=True)
            Image.fromarray(pixels).save(frame)
        encoder = Encoder()
        with (
            patch.dict(os.environ),
            patch.object(torch.hub, "load", return_value=encoder) as loader,
            patch.dict(sys.modules, {"trellis": None, "trellis.pipelines": None}),
        ):
            inference.run_dinov2(args)
        self.assertEqual(loader.call_args.args[1], "dinov2_vitl14_reg")
        self.assertEqual(encoder.seen, ((1, 3, 518, 518), True, False))
        self.assertFalse((args.out / "held.npy").exists())
        result = np.load(args.out / "one.npy")
        self.assertEqual((result.shape, result.dtype), (TOKEN_SHAPE, np.float16))
        self.assertAlmostEqual(float(result[0].astype(np.float32).std()), 1.0, places=3)

    def test_trellis_environment_error(self):
        with patch.dict(os.environ), patch.dict(sys.modules, {"trellis": None}):
            with self.assertRaisesRegex(ValueError, "trellis.repo"):
                inference.check_trellis(SimpleNamespace(trellis_repo=None))

    def test_v144b_uses_base_trellis_without_flow_or_openclip(self):
        with patch.dict(sys.modules, {"train.flow": None, "open_clip": None}):
            self._check_pretrained_pipeline("v144b")

    def test_v143_uses_base_trellis_without_flow_or_openclip(self):
        with patch.dict(sys.modules, {"train.flow": None, "open_clip": None}):
            self._check_pretrained_pipeline("v143")

    def test_c_pretrained_image_pipeline_and_resume(self):
        self._check_pretrained_pipeline("c")

    def test_c2_pretrained_image_pipeline_and_resume_without_lora(self):
        with patch.dict(sys.modules, {"train.flow": None, "train.v4_predict": None}):
            self._check_pretrained_pipeline("c2")

    def _check_pretrained_pipeline(self, variant):
        seen = []
        args = SimpleNamespace(
            variant=variant,
            pred=self.root / "pred/tokens",
            gen_names=self.root / "gen/uids.txt",
            out=self.root / "gen/meshes",
            seed=42,
            simplify=0.9,
            texture_size=64,
            resume=True,
        )
        args.pred.mkdir(parents=True)
        args.gen_names.parent.mkdir(parents=True)
        args.gen_names.write_text("y\nx\n")
        for i, uid in enumerate("xyz"):
            np.save(args.pred / f"{uid}.npy", np.full(TOKEN_SHAPE, i, np.float16))

        class Pipeline:
            device = "cpu"

            def sample_sparse_structure(pipe, cond, count):
                self.assertFalse(torch.is_grad_enabled())
                self.assertEqual(count, 1)
                self.assertEqual(torch.initial_seed(), 42)
                self.assertEqual(set(cond), {"cond", "neg_cond"})
                self.assertEqual(tuple(cond["cond"].shape), (1, *TOKEN_SHAPE))
                self.assertEqual(cond["neg_cond"].count_nonzero().item(), 0)
                seen.append(float(cond["cond"][0, 0, 0]))
                return "coordinates"

            def sample_slat(pipe, cond, coords):
                self.assertEqual(coords, "coordinates")
                self.assertEqual(float(cond["cond"][0, 0, 0]), seen[-1])
                return "appearance"

            def decode_slat(pipe, slat, kinds):
                self.assertEqual(slat, "appearance")
                self.assertEqual(kinds, ["mesh", "gaussian"])
                return {"mesh": [1], "gaussian": [2]}

        def to_glb(gaussian, mesh, **kwargs):
            self.assertTrue(torch.is_grad_enabled())
            self.assertEqual((gaussian, mesh), (2, 1))
            self.assertEqual(kwargs["texture_size"], 64)
            return SimpleNamespace(export=lambda name: Path(name).write_bytes(sample_glb()))

        utils = SimpleNamespace(postprocessing_utils=SimpleNamespace(to_glb=to_glb))
        with (
            patch.dict(sys.modules, {"trellis.utils": utils}),
            patch.object(inference, "load_pipeline", return_value=Pipeline()) as loader,
            torch.random.fork_rng(devices=[]),
        ):
            self.assertEqual(inference.generate_base(args), args.out)
            self.assertEqual(seen, [1.0, 0.0])
            self.assertEqual((args.out / "x/x.glb").read_bytes(), sample_glb())
            self.assertFalse((args.out / "z").exists())
            inference.generate_base(args)
            loader.assert_called_once()
            self.assertEqual(len(seen), 2)
            # A truncated GLB must not count as a completed object on resume.
            (args.out / "x/x.glb").write_bytes(b"glTF")
            with self.assertRaisesRegex(ValueError, "Invalid GLB"):
                inference.generate_base(args)
            args.gen_names.write_text("unknown\n")
            with self.assertRaises(FileNotFoundError):
                inference.generate_base(args)
            args.gen_names.write_text("z\n")
            np.save(args.pred / "z.npy", np.zeros((1, 1024), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "token matrix"):
                inference.generate_base(args)
            np.save(args.pred / "z.npy", np.full(TOKEN_SHAPE, np.nan, np.float16))
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                inference.generate_base(args)

    def test_cd_merges_adapter_before_sampling_once_and_rejects_stale_weights(self):
        args = SimpleNamespace(
            variant="cd",
            model="fixture",
            steps=9,
            weights=self.root / "decoder_9.pt",
            pred=self.root / "tokens",
            gen_names=self.root / "uids.txt",
            out=self.root / "meshes",
            seed=42,
            simplify=0.9,
            texture_size=64,
        )
        args.pred.mkdir()
        args.gen_names.write_text("x\ny\n")
        for uid in "xy":
            np.save(args.pred / f"{uid}.npy", np.zeros(TOKEN_SHAPE, np.float16))
        ckpt = dict(
            format="roi-prism-v14-v1",
            variant="cd",
            step=9,
            bank="digest",
            subjects=["sub-0001"],
            network=dict(width=8, clip_dim=8, n_subjects=1, adapter_dim=4),
            model={"fixture": torch.zeros(1)},
            classes=SYN,
            text=torch.nn.functional.normalize(torch.randn(len(SYN), 8)),
            flow=dict(model=args.model, rank=1, alpha=2),
            lora={
                f"blocks.0.cross_attn.{name}.lora_{factor}": torch.ones(1, 1)
                for name in ("to_q", "to_kv")
                for factor in "AB"
            },
        )
        attn = SimpleNamespace(to_q=torch.nn.Linear(1, 1), to_kv=torch.nn.Linear(1, 2))
        for layer in (attn.to_q, attn.to_kv):
            torch.nn.init.zeros_(layer.weight)
        flow = SimpleNamespace(blocks=[SimpleNamespace(cross_attn=attn)])
        pipe = SimpleNamespace(models={"sparse_structure_flow_model": flow}, device="cpu")

        def export(pipeline, tokens, target, options):
            self.assertIs(pipeline, pipe)
            self.assertEqual(attn.to_q.weight.item(), 2)
            self.assertEqual(attn.to_kv.weight.tolist(), [[0], [2]])
            target.parent.mkdir(parents=True)
            target.write_bytes(sample_glb())

        with (
            patch.object(inference, "load_pipeline", return_value=pipe) as loader,
            patch.object(inference, "_export_mesh", side_effect=export) as exporter,
        ):
            for changes in (
                {"format": "old"},
                {"variant": "c"},
                {"step": 8},
                {"flow": dict(ckpt["flow"], model="wrong")},
                {"flow": None},
                {"lora": {}},
            ):
                torch.save(dict(ckpt, **changes), args.weights)
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    inference.generate_base(args)
                exporter.assert_not_called()
            loader.reset_mock()
            torch.save(ckpt, args.weights)
            with patch.object(torch, "load", wraps=torch.load) as load:
                inference.generate_base(args)
                inference.generate_base(args)
                load.assert_called_once_with(args.weights, map_location="cpu", weights_only=True)
            loader.assert_called_once_with(args)
            self.assertEqual(exporter.call_count, 2)

    def test_shared_pipeline_loads_and_merges_only_once(self):
        args = SimpleNamespace(variant="cd")
        with (
            patch.object(inference, "load_pipeline") as load,
            patch.object(inference, "_apply_flow_adapter") as apply,
        ):
            shared = inference.generation_pipeline(args)
            load.assert_not_called()
            self.assertIs(shared(), shared())
            load.assert_called_once_with(args)
            apply.assert_called_once_with(load.return_value, args)

    def test_train_only_a12_with_held_out_objects_and_six_view_outputs(self):
        args = SimpleNamespace(
            data_root=self.root,
            frames=self.root / "frames",
            glb=self.root / "gen/meshes",
            out=self.root / "a12",
            iterations=2,
            alpha_threshold=127,
            stimulus_threshold=235,
            percentile=99,
            k_max=3,
            hold=0.25,
            view=0,
            res=16,
            views=6,
            elev=30,
        )
        train, held = split_for_v4(list("abcd"), args.hold)
        self.assertEqual(len(held), 1)
        ann = self.root / "annotations"
        ann.mkdir()
        (ann / "core_train_list.txt").write_text("cat/a\ncat/b\ncat/c\ncat/d\n")
        (ann / "core_test_list.txt").write_text("cat/x\ncat/y\n")
        # No held-out or test frames exist. Calibration must not read them.
        for uid in train:
            dest = args.frames / uid / "0.png"
            dest.parent.mkdir(parents=True)
            Image.new("RGB", (8, 8), (120, 120, 120)).save(dest)
        for uid in "xy":
            dest = args.glb / uid / f"{uid}.glb"
            dest.parent.mkdir(parents=True)
            dest.write_bytes(sample_glb())
        (args.glb.parent / "uids.txt").write_text("y\nx\n")
        rounds = []

        def render(job):
            value = [60, 100, 120][len(rounds)]
            rounds.append(job.views)
            for uid in "xy":
                self.assertTrue((job.glb / uid / f"{uid}.glb").is_file())
                folder = job.out / uid
                folder.mkdir(parents=True, exist_ok=True)
                for view in range(job.views):
                    pixels = Image.new("RGBA", (8, 8), (value, value, value, 255))
                    pixels.save(folder / f"{view}.png")

        with patch.object(evaluate, "render_views", side_effect=render):
            meshes = generation.run_a12(args)
            self.assertEqual(rounds, [6, 1, 6])
            out = args.out / "external"
            self.assertEqual(meshes, out / "round_2/meshes")
            self.assertEqual((out / "uids.txt").read_text(), "y\nx\n")
            self.assertEqual(json.loads((out / "manifest.json").read_text())["hold"], 0.25)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["target"], 120)
            self.assertEqual([x["mae"] for x in summary["rounds"]], [60, 20, 0])
            doc, binary = generation._read_glb(meshes / "x/x.glb")
            self.assertEqual(binary, b"geometry")
            rgb = doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
            np.testing.assert_allclose(rgb, [0.24, 0.48, 0.72, 1.0])
            self.assertEqual((args.glb / "x/x.glb").read_bytes(), sample_glb())
            args.k_max = 4
            with self.assertRaisesRegex(ValueError, "Changed inputs"):
                generation.run_a12(args)
            (args.glb.parent / "uids.txt").write_text("x\n")
            with self.assertRaisesRegex(ValueError, "do not match"):
                generation.run_a12(args)


class A12TextureTests(unittest.TestCase):
    def test_gain_is_cumulative_and_bounded(self):
        self.assertEqual(generation.next_gain(1, 100, 50, 0.2), (2, 2, 3))
        self.assertEqual(generation.next_gain(2, 100, 80, 0.2), (2.5, 2.5, 3))
        self.assertEqual(generation.next_gain(2, 100, 80, 0.5), (2, 2.5, 2))
        self.assertEqual(generation.next_gain(1, 100, 0, 0), (3, 100000, 3))
        for args in ((1, 0, 30, 1), (1, 30, -1, 1), (1, 30, 1, np.nan)):
            with self.assertRaises(ValueError):
                generation.next_gain(*args)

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
        source_bytes = generation._glb_bytes(doc, binary)
        with TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "source.glb", Path(tmp) / "corrected.glb"
            source.write_bytes(source_bytes)
            self.assertAlmostEqual(generation.tex_p99(source), 0.21586050)
            generation.scale_glb(source, target, 1)
            self.assertEqual(target.read_bytes(), source_bytes)
            with self.assertRaises(ValueError):
                generation.scale_glb(source, source, 2)
            generation.scale_glb(source, target, 2.5)
            self.assertEqual(source.read_bytes(), source_bytes)
            scaled, data = generation._read_glb(target)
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
            source.write_bytes(generation._glb_bytes(doc, binary))
            self.assertAlmostEqual(generation.tex_p99(source, 50), 0.3)
            self.assertEqual(generation.scale_glb(source, target, 2), 0)
            scaled, data = generation._read_glb(target)
            factor = scaled["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"]
            self.assertEqual(factor, [0.4, 0.6, 1.0, 0.5])
            doc["materials"] = [{}]
            source.write_bytes(generation._glb_bytes(doc, binary))
            with self.assertRaises(ValueError):
                generation.tex_p99(source)


if __name__ == "__main__":
    unittest.main()
