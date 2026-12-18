"""Structural and numerical checks for the ROI-first model and setup."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from omegaconf import OmegaConf

import prepare_roi
from train.model import fMRI_Encoder, EncoderConfig
from prism import Settings
from train.roi_model import ROIPrism


class ROIModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        e = fMRI_Encoder(EncoderConfig(embed_dim=16, encoder_depth=1, num_heads=2))
        mask = torch.zeros(2, 6, 256)
        for r in range(6):
            mask[0, r, r * 20 : r * 20 + r + 2] = 0.6
            mask[1, r, 130 + r * 20 : 130 + r * 20 + r + 1] = 0.8
        self.model = ROIPrism([e, e], 13, 2, 5, mask, 8, n_query=5, decoder_dim=48)
        self.model.bank_h.normal_()
        self.model.bank_ok.fill_(True)
        self.x = torch.randn(3, 2, 256, 256)
        self.sid = torch.tensor([1, 0, 1])
        self.frames = torch.tensor([[2, 3]]).expand(3, -1)

    def test_select_before_attention_and_keep_positions(self):
        m = self.model.eval()
        sequences = []
        e = m.encoders[0]
        hook = e.blocks[0].register_forward_pre_hook(
            lambda _, args: sequences.append(args[0].clone())
        )
        pooled = m.encode_frames(self.x, self.sid)
        hook.remove()
        self.assertEqual(len(sequences), 12)
        self.assertEqual([x.shape[1] for x in sequences], list(range(3, 9)) + list(range(2, 8)))
        # The first subject in the routing loop is subject 0, sample row 1.
        x = self.x[1, :, None]
        x = (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), correction=0, keepdim=True) + 1e-6)
        expected = e.patch_embed(x) + e.pos_embed[:, 1:]
        torch.testing.assert_close(sequences[4][:, 1:], expected[:, 80:86])
        for i in range(3):
            torch.testing.assert_close(
                pooled[i : i + 1], m.encode_frames(self.x[i : i + 1], self.sid[i : i + 1])
            )

    def test_both_branches_train_from_reconstruction(self):
        m = self.model.train()
        self.assertFalse(m.encoders[0].training)
        out = m(self.x, self.frames, self.sid, bank_idx=torch.tensor([1, 2, 3]))
        self.assertEqual(tuple(out["cond_tokens"].shape), (3, 5, 1024))
        out["cond_tokens"].square().mean().backward()
        for layer in (m.bank_lin[-1], m.temporal.out, m.sem_in[0], m.app_in[0]):
            self.assertTrue(layer.weight.grad.isfinite().all())
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        self.assertFalse(any(x.grad is not None for x in m.encoders.parameters()))

    def test_eval_does_not_update_or_depend_on_other_batch_items(self):
        m = self.model.eval()
        before = m.bank_h.clone()
        with torch.no_grad():
            idx = torch.tensor([0, 1, 2])
            out = m(self.x, self.frames, self.sid, bank_idx=idx)
            one = m(self.x[:1], self.frames[:1], self.sid[:1], bank_idx=idx[:1])
            torch.testing.assert_close(
                out["cond_tokens"][:1], one["cond_tokens"], atol=1e-5, rtol=1e-4
            )
            self.assertTrue(torch.equal(before, m.bank_h))
        with self.assertRaisesRegex(ValueError, "UID"):
            m.train()(self.x, self.frames, self.sid)


class ConfigTest(unittest.TestCase):
    def test_prepare_from_v4(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "mind3d_pp.yaml")
            cfg.paths.workspace = str(root)
            cfg.paths.outputs = str(root / "original")
            cfg.paths.encoder = str(root / "pretrained.pt")
            cfg.training.stages.a19.init_from = "v4.pt"
            cfg.training.stages.s3.resume = True
            cfg.training.batch_size = 7
            original = root / "orig.yaml"
            out = root / "roi.yaml"
            OmegaConf.save(cfg, original)
            content = original.read_bytes()
            ann = root / "fMRI-Shape" / "annotations"
            ann.mkdir(parents=True)
            (ann / "core_train_list.txt").write_text("03001627/a\n03001627/b\n03001627/c")
            priors = root / "priors"
            priors.mkdir()
            rng = np.random.default_rng(1)
            subjects = ["sub-0006", "sub-0007"]
            for subject in subjects:
                np.savez(priors / (subject + ".npz"), atlas=np.eye(6, 256, dtype=np.float32))
                folder = ann.parent / subject / "npy_data" / "03001627"
                folder.mkdir(parents=True)
                for uid in "abc":
                    np.save(
                        folder / f"{uid}.npy", rng.normal(size=(8, 256, 256)).astype(np.float32)
                    )
            prepare_roi.main(
                [
                    "--config",
                    str(original),
                    "--out-config",
                    str(out),
                    "--subjects",
                    *subjects,
                    "--atlas-dir",
                    str(priors),
                ]
            )
            ready = Settings(out)
            self.assertEqual(ready.outputs, root / "original_roi")
            self.assertEqual(ready.encoder, str(root / "pretrained.pt"))
            self.assertEqual(ready.checkpoint, ready.outputs / "s3/model_final.pt")
            self.assertEqual(ready.meshes, ready.outputs / "inference/sub-0006_keep/meshes")
            self.assertIsNone(ready.batch_size)
            self.assertEqual(ready.subjects, ",".join(subjects))
            self.assertFalse(ready.config.training.stages.s3.resume)
            self.assertIsNone(ready.config.training.stages.a19.init_from)
            self.assertEqual(ready.config.training.stages.s3.val_every, 0)
            self.assertTrue((ready.outputs / "roi_masks/sub-0006.npz").is_file())
            self.assertEqual(content, original.read_bytes())


if __name__ == "__main__":
    unittest.main()
