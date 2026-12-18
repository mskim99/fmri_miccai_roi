"""Shared training with three subjects, a tiny flow and real DINO tensor dimensions."""

import csv
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np
import torch

from test import test_v4_joint as joint
from train import pipeline, v4_train as v4
from train.roi_masks import ROI_NAMES
from train.v4_decoder import ROITokenDecoder


class SharedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.fx = fx = joint.V4JointTests()
        self.addCleanup(fx.doCleanups)
        fx.setUp()
        args = self.args = fx.args
        self.subs = args.shared_subjects = ["sub-0001", "sub-0006", "sub-0007"]
        args.subject = ",".join(self.subs)
        args.g33_hash = {s: str(i) * 64 for i, s in enumerate(self.subs)}
        original = args.profiles
        args.profiles = {}
        args.bs = args.accum = 2
        args.out = args.data_root / "v4_shared"
        for idx, sub in enumerate(self.subs):
            folder = args.data_root / sub / "g33/train/profiles"
            folder.mkdir(parents=True)
            args.profiles[sub] = folder
            for path in original.glob("*.npy"):
                np.save(folder / path.name, np.load(path) + idx)

    def test_exact_resume_balancing_loss_logging_and_validation(self):
        a = self.args
        log = self.fx.fit(steps=3)
        self.assertIn("[V4 SHARED]", log)
        for sub in self.subs:
            self.assertIn(f"{sub} seen=", log)
        with (a.out / "train_log.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["step"] for r in rows], ["0", "1", "2", "3"])
        previous = [0] * 3
        for r in rows:
            counts = [int(r["seen_" + s]) for s in self.subs]
            self.assertEqual(sum(counts), int(r["step"]) * a.bs * a.accum)
            self.assertLessEqual(max(counts) - min(counts), 1)
            if r["loss"]:
                weights = [n - p for n, p in zip(counts, previous)]
                losses = [float(r["loss_" + s]) for s in self.subs]
                self.assertAlmostEqual(float(r["loss"]), np.average(losses, weights=weights))
            if r["val_loss"]:
                vals = [float(r["val_loss_" + s]) for s in self.subs]
                self.assertAlmostEqual(float(r["val_loss"]), np.mean(vals))
            previous = counts
        resumed = a.data_root / "resumed"
        self.fx.fit(out=resumed, steps=1)
        self.fx.fit(out=resumed, steps=3, resume=True)
        for name in ("ft_3.pt", "lora_3.pt", "state_latest.pt"):
            left, right = [joint.load(d / name) for d in (a.out, resumed)]
            if name == "state_latest.pt":
                self.assertEqual(left.keys(), right.keys())
                for key in ("settings", "subject_counts", "sampler", "step", "remaining"):
                    self.assertEqual(left[key], right[key])
                for key in ("online", "decoder", "rng_cpu", "opt"):
                    torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
            else:
                torch.testing.assert_close(left, right, rtol=0, atol=0)
        self.assertEqual(left["subject_counts"], [4] * 3)
        self.assertEqual(left["sampler"]["drawn"], 12)
        for branch in ("semantic_branch", "appearance_branch"):
            film = left["decoder"][f"{branch}.subject_film"]
            self.assertTrue((film.flatten(1).norm(dim=1) > 0).all())
            self.assertFalse(torch.equal(film[0], film[1]))
        with self.assertRaisesRegex(ValueError, "settings"):
            self.fx.fit(resume=True, steps=4, g33_hash={s: "changed" for s in self.subs})
        right["sampler"]["drawn"] = 4
        torch.save(right, resumed / "state_latest.pt")
        with self.assertRaisesRegex(ValueError, "sampler position"):
            self.fx.fit(out=resumed, steps=4, resume=True)

    def test_shared_targets_per_subject_profiles_and_corrupt_exclusion(self):
        a = self.args
        uids = sorted("abcd")
        train, val = v4.split_for_v4(uids, a.hold)
        excluded, uid = train[:2]
        a.excluded_uids = {excluded}
        for folder in [a.z, a.tokens, *a.profiles.values()]:
            (folder / f"{excluded}.npy").unlink()
        with redirect_stdout(StringIO()):
            used, held = v4._split(a)
        self.assertEqual(used, [u for u in train if u != excluded])
        self.assertEqual(held, val)
        tokens, z, profiles = v4._batch(a, [uid, uid], [2, 0])
        for values in (tokens, z):
            self.assertTrue(torch.equal(values[0], values[1]))
        torch.testing.assert_close(profiles[0] - profiles[1], torch.full_like(profiles[0], 2))
        sampled = []
        original = v4._batch

        def record(args, uids, subject_indices):
            sampled.extend(zip(subject_indices, uids))
            return original(args, uids, subject_indices)

        with patch.object(v4, "_batch", side_effect=record):
            self.fx.fit(steps=1, bs=3, accum=2)
        self.assertEqual(
            {(i, u) for i, u in sampled if u not in held}, {(i, u) for i in range(3) for u in used}
        )
        self.assertEqual(sum(u in held for _, u in sampled), 2 * len(held) * 3)
        ckpt = joint.load(a.out / "decoder_1.pt")
        self.assertEqual(ckpt["refs"], a.refs)
        self.assertIn(f"cat/{excluded}", a.refs)
        self.assertEqual(ckpt["model"]["semantic_branch.project.weight"].shape[1], 3)

    def test_every_subject_must_use_the_same_bank_and_reference_order(self):
        a = self.args
        folders = {s: d.parents[1] for s, d in a.profiles.items()}
        for s, d in folders.items():
            meta = dict(
                format="g33-roi-v1",
                source="roi",
                subject=s,
                hold=a.hold,
                bank="digest",
                splits=pipeline._annotation_hash(a.data_root),
                peers=self.subs,
                refs=a.refs,
                roi_names=list(ROI_NAMES),
            )
            (d / "manifest.json").write_text(json.dumps(meta))
        pipeline._shared_sources(folders, a.hold, a.data_root)
        for diff in ({"bank": "other"}, {"refs": a.refs[::-1]}, {"peers": self.subs[:-1]}):
            with self.subTest(diff=diff):
                (d / "manifest.json").write_text(json.dumps({**meta, **diff}))
                with self.assertRaisesRegex(ValueError, "Bank"):
                    pipeline._shared_sources(folders, a.hold, a.data_root)
        with self.assertRaisesRegex(ValueError, "aligned"):
            self.fx.fit(profiles={self.subs[0]: a.profiles[self.subs[0]]})
        bad = a.profiles[self.subs[-1]] / "a.npy"
        np.save(bad, np.zeros((6, 3), dtype=np.float16))
        with self.assertRaisesRegex(ValueError, "float32"):
            self.fx.fit()

    def test_default_model_parameter_counts(self):
        model = ROITokenDecoder(1300, 128, n_subjects=3)
        count = sum(p.numel() for p in model.parameters())
        private = sum(p.numel() for n, p in model.named_parameters() if n.endswith("subject_film"))
        self.assertEqual(private, 3 * 3072)
        self.assertEqual(count - private, 1005952)
        self.assertEqual(
            sum(p.numel() for p in ROITokenDecoder(1300).parameters()), count - private
        )
