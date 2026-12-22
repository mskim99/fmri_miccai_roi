"""CPU integration of C-2, C and C+D training, exact resume and fMRI-only prediction."""

import csv
import json
import sys
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from preprocess import SYN
from test.test_clip_targets import TinyTeacher
from test.test_flow import TinyFlow, fake_trellis
from train.clip_targets import prepare_clip
from train.g33_bank import run_g33
from train.g33_feat import TOKEN_SHAPE, split_for_v4
from train.roi_masks import ROI_NAMES
from train.shape_targets import LATENT_SHAPE, prepare_shapes
from train.v4_decoder import GLOBAL, PATCHES, ROITokenDecoder
from train.v4_predict import predict, verify_predictions
from train.v4_train import train


class CDIntegrationTests(unittest.TestCase):
    def build_fixture(self, variant):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        out = root / "output"
        subjects = ["sub-0001", "sub-0006", "sub-0007"]
        # The peer participates in matching only. Training IDs differ from Bank indices.
        peers = ["sub-0000", *subjects]
        encoder = root / "frozen.pt"
        encoder.write_bytes(b"mock fMRI encoder")
        self.args = a = SimpleNamespace(
            variant=variant,
            out=out,
            model="synthetic",
            trellis_repo=None,
            rank=2,
            alpha=2.0,
            tok_noise=0.36,
            p_uncond=0.1,
            grad_ckpt=False,
            flow_lr=0.001,
            zgt=root / "latents",
            voxels=root / "voxels",
            gt_mesh=root / "meshes",
            encz_bs=2,
            data_root=root,
            bank_dir=out / "roi_bank",
            atlas_dir=root / "atlas",
            roi_masks=None,
            tau=1.0,
            hold=0.2,
            subs=subjects,
            peers=peers,
            encoders=dict.fromkeys(peers, encoder),
            encoder_config={"embed_dim": 8},
            train_only=True,
            device="cpu",
            frames=root / "frames",
            dino=root / "dino",
            view=0,
            clip_model="ViT-H-14",
            clip_pretrained="laion2b_s32b_b79k",
            clip_bs=3,
            steps=1,
            seed=7,
            accum=3,
            bs=2,
            g33_bs=2,
            log_every=1,
            val_every=1,
            save_every=1,
            decoder_width=8,
            adapter_dim=4,
            decoder_lr=0.001,
            logit_scale=10.0,
            sem_weight=1.0,
            app_weight=1.0,
            dino_weight=1.0,
            global_weight=1.0,
            residual_weight=1.0,
            flow_weight=1.0,
            cache_dino=True,
            bf16=False,
            resume=False,
            drop_roi=None,
            limit=0,
        )
        self.training = out / variant
        if variant == "cd":
            a.zgt.mkdir()
        rng = np.random.default_rng(710)
        a.dino.mkdir()
        a.atlas_dir.mkdir()
        refs, held = split_for_v4("abcde", a.hold)
        self.test_uids = ["y", "x"]
        keys = [f"{SYN[i // 2]}/{uid}" for i, uid in enumerate(refs + held)]
        tests = [f"{SYN[0]}/{uid}" for uid in self.test_uids]
        ann = root / "annotations"
        ann.mkdir()
        # Bank columns follow the annotation order, deliberately reversed here.
        (ann / "core_train_list.txt").write_text("\n".join(keys[::-1]))
        (ann / "core_test_list.txt").write_text("\n".join(tests))
        self.rows = {}
        self.test_scans = []
        for sub in peers:
            np.savez(a.atlas_dir / f"{sub}.npz", atlas=np.eye(6, 256), subject=sub)
            for key in keys + tests if sub in subjects else keys[: len(refs)]:
                path = root / sub / "npy_data" / f"{key}.npy"
                path.parent.mkdir(parents=True, exist_ok=True)
                if key in tests:
                    # Make all test fMRI inaccessible until training and resume are finished.
                    self.test_scans.append(path)
                else:
                    np.save(path, rng.integers(0, 255, (8, 256, 256), dtype=np.uint8))
                x = torch.from_numpy(rng.standard_normal((6, 8), dtype=np.float32))
                self.rows[sub, key] = F.normalize(x - x.mean(dim=-1, keepdim=True), dim=-1)
        # No test stimulus images or test DINO tokens exist anywhere in this fixture.
        for uid, color in zip(refs + held, ("red", "blue", "lime", "purple", "orange")):
            folder = a.frames / uid
            folder.mkdir(parents=True)
            Image.new("RGB", (4, 4), color).save(folder / "0.png")
            dino = rng.standard_normal(TOKEN_SHAPE, dtype=np.float32)
            np.save(a.dino / f"{uid}.npy", dino.astype(np.float16))
            if variant == "cd":
                np.save(a.zgt / f"{uid}.npy", rng.standard_normal(LATENT_SHAPE, dtype=np.float32))

    def encode(self, args, subject, encoder_path, mask, keys):
        self.assertFalse(torch.is_grad_enabled())
        self.assertEqual(mask.shape, (6, 256))
        for start in range(0, len(keys), args.g33_bs):
            batch = keys[start : start + args.g33_bs]
            yield batch, torch.stack([self.rows[subject, k] for k in batch])

    def prepare(self):
        a = self.args
        run_g33(a)
        self.assertTrue(all(not (a.out / sub / "g33/test").exists() for sub in a.subs))
        if a.variant == "c2":
            a.frames.rename(a.data_root / "unused_frames")
            return
        teacher = TinyTeacher()

        def transform(image):
            return torch.tensor(image.getpixel((0, 0)), dtype=torch.float32).view(3, 1, 1)

        stand_in = SimpleNamespace(
            create_model_and_transforms=lambda *args, **kwargs: (teacher, None, transform),
            get_tokenizer=lambda name: lambda prompts: torch.arange(len(prompts) * 3).view(-1, 3),
        )
        with patch.dict(sys.modules, {"open_clip": stand_in}):
            prepare_clip(a)
        self.assertEqual(teacher.batches, [3, 2])
        self.assertFalse(teacher.scale.requires_grad)
        if a.variant == "cd":
            self.assertEqual(prepare_shapes(a), a.zgt)
        else:
            self.assertFalse(a.zgt.exists())

    def first_update(self):
        """Inspect real batches, including the holdout, before the learned adapter."""
        bank = torch.load(self.args.bank_dir / "bank.pt", weights_only=True)["bank_h"]
        counts = {"train": 0, "held": 0}
        forward = ROITokenDecoder.forward

        def checked(model, queries, subjects, excluded=None, **kwargs):
            self.assertTrue((subjects > 0).all())  # Bank index zero is a peer only.
            if model.training:
                counts["train"] += len(queries)
                self.assertTrue((excluded >= 0).all())
                torch.testing.assert_close(queries, bank[subjects, excluded])
            else:
                counts["held"] += len(queries)
                self.assertTrue((excluded == -1).all())
            return forward(model, queries, subjects, excluded, **kwargs)

        with patch.object(ROITokenDecoder, "forward", checked):
            train(self.args)
        self.assertEqual(counts, {"train": 6, "held": 3})

    def checkpoint(self):
        ckpt = torch.load(self.training / f"decoder_{self.args.steps}.pt", weights_only=True)
        manifest = json.loads((self.training / "manifest.json").read_text())
        self.assertEqual(ckpt["format"], "roi-prism-v14-v1")
        self.assertEqual(ckpt["variant"], self.args.variant)
        self.assertEqual(ckpt["step"], self.args.steps)
        self.assertEqual(ckpt["subjects"], self.args.subs)
        self.assertEqual(ckpt["network"]["n_subjects"], len(self.args.peers))
        state = torch.load(self.training / "state_latest.pt", weights_only=True)
        for key in ("format", "network", "bank", "variant", "subjects", "flow"):
            self.assertEqual(ckpt[key], manifest[key])
            self.assertEqual(state[key], manifest[key])
        self.assertEqual(state["sampler"]["drawn"], 6 * self.args.steps)
        self.assertTrue(state["optimizer"]["state"])
        torch.testing.assert_close(state["model"], ckpt["model"], rtol=0, atol=0)
        if self.args.variant == "cd":
            for key in ("model", "rank", "alpha"):
                self.assertEqual(ckpt["flow"][key], getattr(self.args, key))
            self.assertEqual(len(ckpt["lora"]), 4)
            torch.testing.assert_close(state["lora"], ckpt["lora"], rtol=0, atol=0)
            for target in ("to_q", "to_kv"):
                B = ckpt["lora"][f"blocks.0.cross_attn.{target}.lora_B"]
                self.assertGreater(B.abs().sum().item(), 0.0)
        else:
            self.assertIsNone(ckpt["flow"])
            self.assertIsNone(ckpt["lora"])
        self.assertFalse(list(self.training.glob("ft_*.pt")))
        self.assertFalse(list(self.training.glob("lora_*.pt")))
        with (self.training / "train_log.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        last = rows[-1]
        self.assertEqual([int(row["step"]) for row in rows], list(range(1, self.args.steps + 1)))
        self.assertEqual(int(last["step"]), self.args.steps)
        terms = ["dino_global", "dino_residual"]
        if self.args.variant == "c2":
            self.assertIsNone(ckpt["network"]["clip_dim"])
            self.assertTrue({"text", "classes"}.isdisjoint(ckpt))
            self.assertTrue(
                {"clip", "sem_weight", "app_weight", "logit_scale", "zgt"}.isdisjoint(manifest)
            )
            for prefix in ("", "val_"):
                for key in ("semantic", "appearance", "accuracy", "flow", "dino"):
                    self.assertNotIn(prefix + key, last)
        else:
            terms += ["semantic", "appearance", "flow"]
            if self.args.variant == "cd":
                self.assertGreater(float(last["flow"]), 0.0)
                self.assertGreater(float(last["val_flow"]), 0.0)
            else:
                self.assertEqual(float(last["flow"]), 0.0)
        # Exercise the actual combined loss with unit component weights.
        for prefix in ("", "val_"):
            for name in ("loss", *terms):
                self.assertTrue(np.isfinite(float(last[prefix + name])), name)
            total = sum(float(last[prefix + k]) for k in terms)
            self.assertAlmostEqual(float(last[prefix + "loss"]), total, places=5)
        for sub in self.args.subs:
            self.assertEqual(int(last[f"seen_{sub}"]), 2 * self.args.steps)
        self.assertNotIn("seen_sub-0000", last)
        return ckpt

    def check_predictions(self, subject):
        a = self.args
        suffix = f"_drop_{a.drop_roi}" if a.drop_roi else ""
        folder = a.out / subject / f"{a.variant}_step_{a.steps}{suffix}" / "pred"
        verify_predictions(folder, self.training / f"decoder_{a.steps}.pt", self.test_uids)
        meta = json.loads((folder / "manifest.json").read_text())
        self.assertEqual(meta["subject_index"], a.peers.index(subject))
        self.assertEqual(meta["v4_mode"], a.variant)
        self.assertEqual(meta["decoder_format"], "roi-prism-v14-v1")
        with np.load(folder / "analysis.npz", allow_pickle=False) as z:
            self.assertEqual(list(z["uids"]), self.test_uids)
            self.assertEqual(list(z["roi_names"]), list(ROI_NAMES))
            shapes = {"global_attn": (2, GLOBAL + 1, 6), "patch_attn": (2, PATCHES, 6)}
            if a.variant == "c2":
                self.assertEqual(set(z.files), {"uids", "roi_names", *shapes})
            else:
                self.assertEqual(z["logits"].shape, (2, len(SYN)))
                self.assertEqual(list(z["classes"]), SYN)
                shapes.update(sem_attn=(2, 6), app_attn=(2, 6))
            for name, shape in shapes.items():
                attention = z[name]
                self.assertEqual(attention.shape, shape)
                np.testing.assert_allclose(attention.sum(-1), 1, atol=1e-6)
                if a.drop_roi:
                    self.assertTrue((attention[..., ROI_NAMES.index(a.drop_roi)] == 0).all())
        token = np.load(folder / "tokens/y.npy", allow_pickle=False)
        self.assertEqual(token.shape, TOKEN_SHAPE)
        self.assertEqual(token.dtype, np.float16)
        self.assertTrue(np.isfinite(token).all())
        return token

    def train_and_resume(self):
        a = self.args
        self.first_update()
        first = self.checkpoint()
        if a.variant == "c2":
            self.assertFalse((a.out / "clip").exists())
            # A sibling C run may have created a cache since the first save.
            (a.out / "clip").mkdir()
            (a.out / "clip/targets.pt").write_bytes(b"unusable")
            a.sem_weight, a.app_weight, a.logit_scale = None, -1, -1
        a.steps, a.resume = 2, True
        a.bs = 3
        with self.assertRaisesRegex(ValueError, "Changed inputs"):
            train(a)
        a.bs = 2
        if a.variant == "cd":
            # A changed target remains a valid array, but invalidates the run manifest.
            path = a.zgt / "a.npy"
            original = np.load(path, allow_pickle=False)
            np.save(path, -original)
            with self.assertRaisesRegex(ValueError, "Changed inputs"):
                train(a)
            np.save(path, original)
        train(a)
        resumed = self.checkpoint()
        self.assertFalse(torch.equal(first["model"]["adapter.up"], resumed["model"]["adapter.up"]))
        if a.variant == "cd":
            for key in first["lora"]:
                self.assertFalse(torch.equal(first["lora"][key], resumed["lora"][key]), key)
        self.training.rename(a.out / "resumed")
        a.resume, a.cache_dino = False, False
        train(a)
        uninterrupted = self.checkpoint()
        for field in ("model", "lora"):
            torch.testing.assert_close(resumed[field], uninterrupted[field], atol=0, rtol=0)

    def exercise(self, variant):
        self.build_fixture(variant)
        a = self.args
        # Limit patching to these names so lazy optimizer imports survive this test.
        for name in ("open_clip", "trellis"):
            if name in sys.modules:
                self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
            else:
                self.addCleanup(sys.modules.pop, name, None)
            sys.modules[name] = None
        with (
            redirect_stdout(StringIO()) as logs,
            patch("train.g33_bank.encode_batches", self.encode),
        ):
            self.prepare()
            # Reuse exactly the same frozen backbone across all independent model loads.
            torch.manual_seed(22)
            with fake_trellis(TinyFlow()) if variant == "cd" else nullcontext() as loader:
                self.train_and_resume()
                if variant == "cd":
                    self.assertGreaterEqual(loader.call_count, 3)
            if variant == "c2":
                for label in (" | sem ", " | app ", " | flow ", "accuracy", "CLIP"):
                    self.assertNotIn(label, logs.getvalue())
                self.assertFalse(a.zgt.exists())
            # Extend the test queries from fMRI only, without changing the training bank.
            for path in self.test_scans:
                np.save(path, np.zeros((8, 256, 256), dtype=np.uint8))
            a.train_only, a.resume = False, True
            run_g33(a)
            for path in (a.dino, a.frames, a.out / "clip", a.zgt):
                if path.exists():
                    path.rename(path.with_name("unused_" + path.name))
            a.subs = [a.subs[-1]]
            subject = a.subs[0]
            predict(a)
            full = self.check_predictions(subject)
            a.drop_roi = "V2"
            predict(a)
            ablated = self.check_predictions(subject)
            self.assertFalse(np.array_equal(full, ablated))

    def test_pre_v14_run_rejected_before_reading_bank_or_targets(self):
        self.build_fixture("c")
        self.training.mkdir(parents=True)
        (self.training / "manifest.json").write_text('{"format": "roi-prism-cd-v1"}')
        self.args.resume = True
        with patch("train.v4_train.load_bank", side_effect=AssertionError("Bank accessed")):
            with self.assertRaisesRegex(ValueError, "fresh --out"):
                train(self.args)

    def test_legacy_resume_rejected_before_loading_parameters(self):
        from train.v4_train import _restore

        with TemporaryDirectory() as directory:
            root = Path(directory)
            torch.save({"format": "roi-prism-cd-v1"}, root / "state_latest.pt")
            with self.assertRaisesRegex(ValueError, "pre-V14"):
                _restore(root, SimpleNamespace(resume=True), None, None, None, None, False)

    def test_masked_member_still_trains_c_and_never_enters_flow(self):
        from train.v4_train import METRICS, _loss, _Targets, flow_loss, load_bank

        self.build_fixture("cd")
        a = self.args
        with redirect_stdout(StringIO()), patch("train.g33_bank.encode_batches", self.encode):
            self.prepare()
            bank, digest = load_bank(a)
            data = _Targets(a, bank, digest)
        data.flow_mask = torch.ones(len(data.train) + len(data.val), dtype=torch.bool)
        data.flow_mask[0] = False
        data.zgt[0].fill_(float("nan"))
        model = ROITokenDecoder(
            bank["bank_h"],
            bank["bank_ok"],
            width=8,
            adapter_dim=4,
            clip_dim=data.text.shape[1],
            n_subjects=len(a.peers),
        )
        flow = TinyFlow()
        with patch("train.v4_train.flow_loss", wraps=flow_loss) as call:
            loss = _loss(model, flow, data, [(0, 0), (1, 1)], a, False)
            self.assertEqual(len(call.call_args.args[1]), 1)
            self.assertEqual(float(loss[0, METRICS.index("flow")].detach()), 0)
            self.assertTrue(torch.isfinite(loss).all())
            loss[0, 0].backward()
            self.assertGreater(model.adapter.up.grad.abs().sum().item(), 0)
            self.assertTrue(all(p.grad is None or not p.grad.any() for p in flow.parameters()))
            _loss(model, flow, data, [(0, 0), (1, 0)], a, False)
            call.assert_called_once()

    def test_c2_exact_resume_and_predict_without_clip_or_flow(self):
        with patch("train.clip_targets.load_clip", side_effect=AssertionError("CLIP used")):
            self.exercise("c2")

    def test_c_exact_resume_and_predict_without_teachers(self):
        self.exercise("c")

    def test_cd_exact_resume_and_predict_without_teachers(self):
        self.exercise("cd")
