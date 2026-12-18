"""Offline CLI smoke test with a tiny real ViT, decoder and synthetic fMRI."""

from types import SimpleNamespace
import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf

import prism
from train import common as train
from train.model import fMRI_Encoder, build_from_ckpt
from preprocess import SYN, load_fmri, FRAMES
from train.roi_masks import ROI_NAMES, build_subject


class ROIPipelineTest(unittest.TestCase):
    def test_training_resume_checkpoint_inference_and_scoring(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            subjects = ["sub-0001", "sub-0006"]
            data, targets = root / "data", root / "targets"
            atlas, masks, outputs = root / "atlas", root / "masks", root / "results"
            for path in (atlas, data / "annotations", targets / "dino"):
                path.mkdir(parents=True)
            references = [f"03001627/ref{i}" for i in range(4)]
            unseen = ["03001627/test0", "03001627/test1"]
            for split, keys in [("train", references), ("test", unseen)]:
                (data / "annotations" / f"core_{split}_list.txt").write_text("\n".join(keys))

            rng = np.random.default_rng(73)
            for i, subject in enumerate(subjects):
                for key in references + unseen:
                    path = data / subject / "npy_data" / f"{key}.npy"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(path, rng.standard_normal((8, 256, 256), dtype=np.float32))
                # Deliberately artificial supports, different for each subject.
                prior = np.zeros((6, 256), np.float32)
                for r in range(6):
                    start = 12 * r + i
                    prior[r, start : start + r + 2] = 1
                np.savez(
                    atlas / f"{subject}.npz", atlas=prior, subject=subject, roi_names=ROI_NAMES
                )
                build_subject(data, atlas, masks, subject)

            for key in references:
                uid = key.split("/")[1]
                np.save(targets / "dino" / f"{uid}.npy", rng.standard_normal((5, 1024), np.float32))
            for name, shape in [("app", (4, 2)), ("bri", (4,))]:
                np.savez(
                    targets / f"{name}_target.npz",
                    keys=references,
                    ok=np.ones(4, bool),
                    **{name: rng.standard_normal(shape, np.float32)},
                )

            config = root / "experiment.yaml"
            cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "mind3d_pp.yaml")
            cfg.use_environment = False
            cfg.device = "cpu"
            cfg.paths.workspace = str(root)
            cfg.paths.data = str(data)
            cfg.paths.targets = str(targets)
            cfg.paths.outputs = str(outputs)
            cfg.paths.checkpoint = str(outputs / "p10/model_final.pt")  # v6 auto-generated YAML
            cfg.paths.encoder = str(root / "frozen.pt")
            cfg.paths.encoders = None
            cfg.paths.run = str(outputs / "predictions")
            cfg.training.subjects = subjects
            cfg.training.roi_masks = str(masks)
            cfg.training.roi_decoder_dim = 48
            cfg.training.roi_queries = 5
            cfg.training.bank_c = 8
            cfg.training.batch_size = 2
            cfg.training.workers = 0
            cfg.training.warmup = 1
            for stage in cfg.training.stages.values():
                stage.max_step, stage.val_every, stage.save_every = 1, 0, 1
            cfg.inference.subject = subjects[0]
            cfg.inference.batch_size = 2
            cfg.inference.save_tokens = True
            enc = cfg.model.params.fmri_encoder_config
            enc.embed_dim, enc.num_heads, enc.encoder_depth = 16, 2, 1
            torch.manual_seed(37)
            torch.save(fMRI_Encoder(enc).state_dict(), cfg.paths.encoder)
            OmegaConf.save(cfg, config)

            def run(*args):
                prism.main(["--config", str(config), *args])

            # The sole mocked dependency is pretrained OpenCLIP text encoding.
            prototypes = torch.nn.functional.normalize(torch.randn(len(SYN), 1024), dim=-1)
            with patch.object(train, "build_prototypes", return_value=prototypes) as mocked:
                run(
                    "s3",
                    "--max_step",
                    "5",
                    "--save_every",
                    "2",
                    "--save_steps",
                    "1,2",
                    "--infer-after",
                    "--infer-out",
                    str(outputs / "chained"),
                )
                stage_dir = outputs / "s3"

                def load(path):
                    return torch.load(path, map_location="cpu", weights_only=True)

                self.assertEqual(
                    sorted(p.name for p in stage_dir.glob("model_step*.pt")),
                    ["model_step1.pt", "model_step2.pt", "model_step4.pt"],
                )
                for i in (1, 2, 4):
                    saved = load(stage_dir / f"model_step{i}.pt")
                    self.assertEqual(saved["step"], i)
                    self.assertEqual(saved["sched"]["last_epoch"], i)
                    self.assertTrue(saved["opt"]["state"])
                    self.assertTrue(saved["model"]["bank_ok"].all())
                    self.assertIn("roi_masks", saved["model"])
                self.assertEqual(load(stage_dir / "model_latest.pt")["step"], 5)
                self.assertNotIn("opt", load(stage_dir / "model_final.pt"))
                old = stage_dir / "model_step2.pt"
                before = old.read_bytes()
                run("s3", "--resume-from", str(old), "--max_step", "3", "--save_every", "3")
                fork = stage_dir / "from_model_step2"
                replay = load(fork / "model_step3.pt")
                self.assertEqual(replay["step"], 3)
                self.assertEqual(replay["sched"]["last_epoch"], 3)
                self.assertTrue(any(int(v["step"]) == 3 for v in replay["opt"]["state"].values()))
                self.assertEqual(load(stage_dir / "model_latest.pt")["step"], 5)
                self.assertEqual(old.read_bytes(), before)
                self.assertIn("복원 step 2", (fork / "progress.log").read_text(encoding="utf-8"))
                run("s3", "--resume", "--max_step", "6", "--save_every", "2")
                self.assertEqual(load(stage_dir / "model_latest.pt")["step"], 6)
                # Step 5 only had a rolling resume file. Keep it when resuming in-place.
                self.assertEqual(load(stage_dir / "model_step5.pt")["step"], 5)
                self.assertEqual(load(stage_dir / "model_step6.pt")["step"], 6)
                self.assertEqual(old.read_bytes(), before)
                run("a19")
                mocked.assert_called_once()

            self.assertFalse((outputs / "p10").exists())
            chained = outputs / "chained" / f"{subjects[0]}_keep"
            self.assertTrue((chained / "components.npz").is_file())
            self.assertEqual(len(list((chained / "tokens").glob("*.npy"))), 2)
            self.assertTrue((chained / "prompt_text.json").is_file())
            s3_log = (stage_dir / "progress.log").read_text(encoding="utf-8")
            self.assertEqual(s3_log.count("[BANK] 시작"), 1)
            self.assertEqual(s3_log.count("[BANK-FINAL] 시작"), 2)
            self.assertLess(s3_log.index("[BANK] 준비 완료"), s3_log.index("[TRAIN] train step 1"))
            self.assertIn("초기화 생략 | 복원 step 5", s3_log)
            self.assertIn("mean_loss(n=5)", s3_log)
            self.assertIn("[READY]", s3_log)
            with (stage_dir / "train_log.csv").open(encoding="utf-8") as handle:
                self.assertEqual([int(r["step"]) for r in csv.DictReader(handle)], [1, 5, 6])

            # Finalization replaces only the Bank. Resume snapshots retain the EMA.
            ck = load(stage_dir / "model_final.pt")
            latest = load(stage_dir / "model_latest.pt")
            self.assertEqual(ck["step"], ck["bank_rebuilt_step"])
            self.assertTrue(ck["bank_rebuilt"])
            self.assertEqual(ck["bank_pairs"], 8)
            self.assertFalse(latest.get("bank_rebuilt", False))
            self.assertIn("opt", latest)
            self.assertNotIn("opt", ck)
            self.assertEqual(ck["references"], references)
            self.assertEqual(ck["subs"], subjects)
            self.assertEqual(ck["args"]["arch"], "roi_v1")
            self.assertTrue(ck["model"]["bank_ok"].all())
            self.assertEqual(ck["model"]["bank_h"].shape, (2, 4, 6, 8))
            self.assertFalse(any(k.startswith("encoders.") for k in ck["model"]))
            for k, v in ck["model"].items():
                if k != "bank_h":
                    self.assertTrue(torch.equal(v, latest["model"][k]), k)
            self.assertFalse(torch.equal(ck["model"]["bank_h"], latest["model"]["bank_h"]))
            args = SimpleNamespace(enc_path=cfg.paths.encoder, enc_dir=None, repo=config)
            restored = build_from_ckpt(ck, args).eval()
            with torch.no_grad():
                for si, subject in enumerate(subjects):
                    x = torch.stack([load_fmri(data, subject, k) for k in references])
                    frames = torch.tensor(FRAMES).expand(len(x), -1)
                    ids = torch.full((len(x),), si, dtype=torch.long)
                    expected = restored.encode_query(x, frames, ids)
                    torch.testing.assert_close(ck["model"]["bank_h"][si], expected, rtol=0, atol=0)
            self.assertTrue(
                torch.equal(
                    load(outputs / "a19/model_final.pt")["model"]["bank_h"], ck["model"]["bank_h"]
                )
            )
            self.assertIn(
                "고정 Bank 재사용", (outputs / "a19/progress.log").read_text(encoding="utf-8")
            )

            # Inference should restore the fitted masks from the checkpoint alone.
            masks.rename(root / "offline_masks")
            targets.rename(root / "offline_targets")
            # Use the intact EMA checkpoint as a pre-finalization input.
            source = stage_dir / "model_latest.pt"
            original = source.read_bytes()
            with patch.object(
                train, "optimizer", side_effect=AssertionError("unexpected training")
            ):
                run(
                    "s3",
                    "--rebuild-bank",
                    str(source),
                    "--infer-after",
                    "--infer-out",
                    str(outputs / "replayed"),
                )
            self.assertEqual(original, source.read_bytes())
            refreshed = load(stage_dir / "rebuilt/model_final.pt")
            self.assertNotIn("opt", refreshed)
            self.assertNotIn("sched", refreshed)
            for k, v in ck["model"].items():
                self.assertTrue(torch.equal(v, refreshed["model"][k]), k)
            self.assertTrue((outputs / "replayed" / f"{subjects[0]}_keep/components.npz").is_file())
            run("infer")
            folder = outputs / "predictions" / f"{subjects[0]}_keep"
            with np.load(folder / "components.npz", allow_pickle=False) as pred:
                self.assertEqual(pred["name"].tolist(), unseen)
                self.assertEqual(pred["roi_profile"].shape, (2, 6, 4))
                self.assertEqual(pred["roi_names"].tolist(), list(ROI_NAMES))
                self.assertEqual(pred["roi_uids"].tolist(), [k.split("/")[1] for k in references])
                self.assertEqual(pred["roi_attn"].shape, (2, 6))
                np.testing.assert_allclose(pred["roi_attn"].sum(1), 1, atol=1e-6)
                self.assertEqual(pred["app"].shape, (2, 2))
                self.assertNotIn("bri", pred)
                for field in ("roi_profile", "app", "cls_score"):
                    self.assertTrue(np.isfinite(pred[field]).all(), field)
                self.assertTrue(np.any(pred["roi_profile"] != 0))
            for key in unseen:
                token = np.load(folder / "tokens" / f"{key.split('/')[1]}.npy")
                self.assertEqual(token.shape, (5, 1024))
                self.assertTrue(np.isfinite(token).all())
            report = outputs / "scores.json"
            run("score", "--no-mesh", "--no-image", "--output", str(report), "--log-every", "0")
            self.assertEqual(json.loads(report.read_text())["known_objects"], 2)

            # Reverse the training list to test UID lookup independent of batch position.
            reordered = root / "reordered.txt"
            reordered.write_text("\n".join(references[::-1]))
            other = root / "reference_predictions"
            run(
                "infer",
                "--split",
                "train",
                "--list",
                str(reordered),
                "--out",
                str(other),
                "--bs",
                "3",
                "--subs",
                subjects[1],
            )
            with np.load(other / f"{subjects[1]}_keep/components.npz", allow_pickle=False) as pred:
                self.assertEqual(pred["name"].tolist(), references[::-1])
                self.assertEqual(pred["roi_profile"].shape, (4, 6, 4))
                for i, key in enumerate(pred["name"]):
                    self.assertFalse(pred["roi_profile"][i, :, references.index(key)].any())


if __name__ == "__main__":
    unittest.main()
