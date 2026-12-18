"""Shared V4 export and checkpoint routing without TRELLIS or a GPU."""

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from train.roi_masks import ROI_NAMES
from train.run_io import fingerprint, write_report
from train.v4_decoder import ROITokenDecoder
from train.v4_predict import predict, verify_predictions


class SharedPredictionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.subjects = ["sub-0001", "sub-0006"]
        self.uids = ["y", "x"]
        refs = ["cat/a", "cat/b"]
        annotations = self.root / "annotations"
        annotations.mkdir()
        (annotations / "core_train_list.txt").write_text("\n".join(refs))
        (annotations / "core_test_list.txt").write_text("cat/y\ncat/x\n")
        self.profiles = np.random.default_rng(33).normal(size=(2, 6, 2)).astype(np.float32)
        hashes = {}
        for sub in self.subjects:
            g33 = self.root / sub / "g33"
            profiles = g33 / "test/profiles"
            profiles.mkdir(parents=True)
            for uid, profile in zip(self.uids, self.profiles):
                np.save(profiles / f"{uid}.npy", profile)
            manifest = g33 / "manifest.json"
            write_report(
                manifest,
                dict(
                    format="g33-roi-v1",
                    source="roi",
                    roi_names=list(ROI_NAMES),
                    subject=sub,
                    hold=0.0,
                    refs=refs,
                ),
            )
            hashes[sub] = fingerprint([manifest])

        torch.manual_seed(33)
        self.model = ROITokenDecoder(2, width=8, n_subjects=2).eval().requires_grad_(False)
        for branch in (self.model.semantic_branch, self.model.appearance_branch):
            branch.subject_film[1].normal_()
        self.v4 = self.root / "v4_shared"
        self.v4.mkdir()
        self.weights = self.v4 / "ft_1.pt"
        self.weights.write_bytes(b"shared flow")
        self.decoder = self.v4 / "decoder_1.pt"
        self.checkpoint = dict(
            format="g33-roi-shared-decoder-v1",
            subjects=self.subjects,
            g33_hashes=hashes,
            step=1,
            refs=refs,
            ft_hash=fingerprint([self.weights]),
            width=8,
            model=self.model.state_dict(),
        )
        torch.save(self.checkpoint, self.decoder)

    def inputs(self, index=1):
        sub = self.subjects[index]
        base = self.root / sub
        args = SimpleNamespace(
            data_root=self.root,
            v4=self.v4,
            subject=sub,
            steps=1,
            limit=0,
            g33=base / "g33",
            v4_mode="shared",
            device="cpu",
            bs=2,
            resume=False,
            out=base / "shared_step_1/pred",
        )
        return args, json.loads((args.g33 / "manifest.json").read_text())

    def test_same_profiles_select_distinct_learned_subject_rows(self):
        outputs = []
        for i in range(2):
            args, meta = self.inputs(i)
            predict(args, meta)
            verify_predictions(args.out, self.weights, self.uids)
            manifest = json.loads((args.out / "manifest.json").read_text())
            self.assertEqual(manifest["subject_index"], i)
            self.assertEqual(manifest["subjects"], self.subjects)
            self.assertEqual(manifest["v4_mode"], "shared")
            with torch.inference_mode():
                expected = self.model(torch.from_numpy(self.profiles), torch.full((2,), i))
            actual = np.stack([np.load(args.out / f"tokens/{uid}.npy") for uid in self.uids])
            np.testing.assert_array_equal(actual, expected.half().numpy())
            outputs.append(actual)
        self.assertFalse(np.array_equal(*outputs))

    def test_resume_subset_requires_only_selected_bank(self):
        args, meta = self.inputs()
        shutil.rmtree(self.root / self.subjects[0])
        args.limit = 1
        args.out = args.out.parents[1] / "shared_step_1_n1/pred"
        predict(args, meta)
        args.resume = True
        with patch.object(ROITokenDecoder, "forward", side_effect=AssertionError("not reused")):
            predict(args, meta)
        verify_predictions(args.out, self.weights, ["y"])
        token = args.out / "tokens/y.npy"
        original = fingerprint([token])
        np.save(token, np.zeros_like(np.load(token)))
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            verify_predictions(args.out, self.weights, ["y"])
        predict(args, meta)
        self.assertEqual(fingerprint([token]), original)

    def test_reject_mismatched_checkpoint_before_export(self):
        args, meta = self.inputs()
        for change in (
            dict(subjects=list(reversed(self.subjects))),
            dict(subjects=[args.subject, args.subject]),
            dict(subjects=[self.subjects[0]]),
            dict(g33_hashes={args.subject: self.checkpoint["g33_hashes"][args.subject]}),
            dict(g33_hashes={**self.checkpoint["g33_hashes"], args.subject: "changed"}),
            dict(refs=["cat/b", "cat/a"]),
            dict(ft_hash="changed"),
            dict(step=2),
            dict(format="g33-roi-decoder-v1"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                torch.save({**self.checkpoint, **change}, self.decoder)
                predict(args, meta)
        torch.save(self.checkpoint, self.decoder)
        del args.v4_mode
        with self.assertRaisesRegex(ValueError, "v4-mode"):
            predict(args, meta)
        self.assertFalse(args.out.exists())

    def test_generation_rejects_cross_subject_and_individual_paths(self):
        args, meta = self.inputs()
        predict(args, meta)
        individual = self.root / args.subject / "v4"
        shutil.copytree(self.v4, individual)
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            verify_predictions(args.out, individual / self.weights.name, self.uids)
        for destination in (
            self.root / self.subjects[0] / "shared_step_1/pred",
            self.root / args.subject / "step_1/pred",
        ):
            shutil.copytree(args.out, destination)
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                verify_predictions(destination, self.weights, self.uids)
        self.weights.write_bytes(b"changed flow")
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            verify_predictions(args.out, self.weights, self.uids)
