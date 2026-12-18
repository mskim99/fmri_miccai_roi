"""Real member CRC failures with the original G33 reference order and V4 CLI."""

import json
import shutil
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

import inference
import prism
from test import test_generation_pipeline as integration
from train import pipeline, v4_train
from train.g33_feat import split_for_v4
from train.run_io import fingerprint
from train.v4_voxels import prepare_voxels


def write_zip(path):
    """Corrupt a's OBJ and b's JPG only, leaving the central directory intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = b"v 1 1 8\nv 7 1 8\nv 1 7 8\nf 1 2 3\n"
    with ZipFile(path, "w") as z:
        z.writestr("cat/a/models/model_normalized.obj", obj + b"# bad-mesh")
        z.writestr("cat/b/images/texture1.jpg", b"bad-image")
        z.writestr("cat/b/models/model_normalized.obj", obj)
    path.write_bytes(
        path.read_bytes().replace(b"bad-mesh", b"BAD-mesh").replace(b"bad-image", b"BAD-image")
    )


class ZipSkipTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.args = SimpleNamespace(
            data_root=root,
            voxels=root / "voxels",
            gt_mesh=root / "GT",
            skip_corrupt_obj=True,
            z=root / "zgt",
        )
        (root / "annotations").mkdir()
        self.ann = root / "annotations/core_train_list.txt"
        self.ann.write_text("cat/a\ncat/b\n")
        (root / "annotations/core_test_list.txt").write_text("cat/x\n")
        self.path = self.args.gt_mesh / "cat.zip"
        write_zip(self.path)

    def test_strict_mode_and_bad_image(self):
        self.args.skip_corrupt_obj = False
        with self.assertRaisesRegex(ValueError, "cat/a.*CRC"):
            prepare_voxels(self.args)
        self.args.skip_corrupt_obj = True
        with patch(
            "train.v4_voxels._surface_voxels", return_value=np.ones(32768, np.uint8)
        ) as pack:
            skipped = prepare_voxels(self.args)
        pack.assert_called_once()
        self.assertEqual([(row["uid"], row["cause"]) for row in skipped], [("a", "crc32")])
        self.assertFalse((self.args.voxels / "a.npy").exists())
        self.assertTrue((self.args.voxels / "b.npy").is_file())

    def test_missing_obj_and_broken_directory_remain_fatal(self):
        self.ann.write_text("cat/c\n")
        with self.assertRaises(FileNotFoundError):
            prepare_voxels(self.args)
        self.path.write_bytes(b"not an archive")
        with self.assertRaisesRegex(ValueError, "Invalid ShapeNet ZIP"):
            prepare_voxels(self.args)

    def test_all_bad_and_stale_report(self):
        self.args.out = self.args.z
        self.args.model = "example"
        self.args.bs = 1
        self.args.resume = True
        self.ann.write_text("cat/a\n")
        with self.assertRaisesRegex(ValueError, "No usable"):
            pipeline._prepare(self.args)
        self.assertEqual(pipeline._skipped_uids(self.args), {"a"})
        self.args.skip_corrupt_obj = False
        with self.assertRaisesRegex(ValueError, "skip-corrupt"):
            pipeline._skipped_uids(self.args)
        self.args.skip_corrupt_obj = True
        self.ann.write_text("cat/b\n")
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            pipeline._skipped_uids(self.args)

    def test_filter_after_original_holdout_split(self):
        self.ann.write_text("".join(f"cat/{k}\n" for k in "dacbe"))
        train, val = split_for_v4("abcde", 0.4)
        args = self.args
        args.hold = 0.4
        args.refs = [f"cat/{k}" for k in "dacbe" if k in train]
        args.excluded_uids = {train[0], val[0]}
        args.subject = "s"
        args.profiles = args.data_root / "profiles"
        args.tokens = args.data_root / "tokens"
        for folder, shape in (
            (args.profiles, (6, len(train))),
            (args.z, v4_train.LATENT_SHAPE),
            (args.tokens, v4_train.TOKEN_SHAPE),
        ):
            folder.mkdir()
            for uid in train[1:] + val[1:]:
                np.save(folder / f"{uid}.npy", np.zeros(shape, dtype=np.float32))
        self.assertEqual(v4_train._split(args), (train[1:], val[1:]))
        args.excluded_uids = set(train)
        with self.assertRaisesRegex(ValueError, "No usable"):
            v4_train._split(args)

    def test_after_g33_continue_v4_for_two_subjects_and_resume(self):
        fixture = integration.GenerationPipelineTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.inputs()
        root, out = fixture.data, fixture.out
        for uid in "xy":
            suffix = f"npy_data/cat/{uid}.npy"
            shutil.copyfile(root / "sub-0001" / suffix, root / "sub-0006" / suffix)
        write_zip(Path(fixture.y.paths.gt_mesh) / "cat.zip")
        vox = Path(fixture.y.paths.targets) / "voxels"
        for uid in "ab":
            (vox / f"{uid}.npy").unlink()
        (Path(fixture.y.paths.targets) / "dino/a.npy").unlink()
        old_voxel = (vox / "c.npy").stat().st_mtime_ns
        calls = []

        def invoke(job, cfg, **kw):
            calls.append(job[0])
            prism.main(["--config", str(cfg.source), *map(str, job), "--device", "cpu"])

        models = SimpleNamespace(
            from_pretrained=lambda path: integration.MiniEncoder()
            if "ss_enc_" in path
            else integration.MiniFlow()
        )
        opts = [
            *fixture.base,
            "--subs",
            "sub-0001,sub-0006",
            "--atlas-dir",
            str(fixture.atlas),
            "--steps",
            "1",
            "--accum",
            "1",
            "--bs",
            "1",
            "--rank",
            "2",
            "--decoder-width",
            "8",
        ]
        fit = [*opts, "--from-stage", "v4", "--to-stage", "v4", "--resume", "--skip-corrupt-obj"]
        with (
            patch.object(prism, "invoke", side_effect=invoke),
            patch.dict(sys.modules, {"trellis": SimpleNamespace(models=models)}),
            patch.object(inference, "_trellis_class"),
            patch("train.v4_voxels._surface_voxels", return_value=np.ones(32768, np.uint8)),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            prism.main([*opts, "--to-stage", "g33"])
            stable = [root / "annotations/core_train_list.txt", out / "roi_bank/bank.pt"]
            digest = fingerprint(stable)
            with self.assertRaises(SystemExit):
                prism.main([*opts, "--from-stage", "v4", "--to-stage", "v4"])
            calls.clear()
            prism.main(fit)
            self.assertEqual(calls, ["v4-encz", "v4", "v4"])
            report = json.loads((out / "zgt/skipped_objs.json").read_text())
            self.assertEqual((report["total"], report["kept"]), (4, 3))
            self.assertEqual([r["uid"] for r in report["skipped"]], ["a"])
            self.assertEqual({p.stem for p in (out / "zgt").glob("*.npy")}, set("bcd"))
            self.assertEqual((vox / "c.npy").stat().st_mtime_ns, old_voxel)
            for sub in ("sub-0001", "sub-0006"):
                state = torch.load(
                    out / sub / "v4/state_latest.pt", map_location="cpu", weights_only=True
                )
                self.assertEqual(state["settings"]["train"], list("bcd"))
                self.assertEqual(len(state["settings"]["refs"]), 4)
                prism.main(
                    [
                        "--config",
                        str(fixture.config),
                        "v4-predict",
                        "--subject",
                        sub,
                        "--steps",
                        "1",
                        "--device",
                        "cpu",
                    ]
                )
                self.assertEqual(
                    {p.stem for p in (out / sub / "step_1/pred/tokens").glob("*.npy")}, set("xy")
                )
            prism.main(fit)
            prism.main([*fit, "--z", str(out / "zgt")])
            # Reuse exactly the same Bank and exclusion report in shared mode.
            calls.clear()
            shared = [*fit, "--v4-mode", "shared", "--steps", "2"]
            prism.main(shared)
            self.assertEqual(calls, ["v4-encz", "v4"])
            state = torch.load(
                out / "v4_shared/state_latest.pt", map_location="cpu", weights_only=True
            )
            self.assertEqual(state["settings"]["train"], list("bcd"))
            self.assertEqual(len(state["settings"]["refs"]), 4)
            self.assertEqual(state["subject_counts"], [1, 1])
            calls.clear()
            prism.main([*shared, "--z", str(out / "zgt"), "--subs", "sub-0006,sub-0001"])
            self.assertEqual(calls, ["v4"])
            self.assertEqual(digest, fingerprint(stable))
            self.assertFalse((vox / "a.npy").exists())
