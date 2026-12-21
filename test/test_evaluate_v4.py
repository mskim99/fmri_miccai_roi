"""CPU checks for standalone evaluation, frame selection and split isolation."""

import csv
import sys
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image

import evaluate_v4 as ev
import preprocess
from train.g33_feat import TOKEN_SHAPE, split_for_v4
from train.run_io import write_report


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class StandaloneEvalTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.uids = ["x", "y"]
        self.sub = "sub-0006"
        self.cfg = self.root / "custom.yaml"
        write(self.cfg, f'paths:\n  data: "{self.data.as_posix()}"\n')
        write(self.data / "annotations/core_train_list.txt", "syn/a\nsyn/b\nsyn/c\n")
        write(self.data / "annotations/core_test_list.txt", "syn/x\nsyn/y\n")

    def make_run(self, mode="method_a", drop=None):
        run = ev.run_path(self.root, self.sub, mode, 9, drop)
        write(run / "gen/uids.txt", "x\ny\n")
        gen = dict(
            uids=self.uids,
            seed=42,
            texture_size=128,
            simplify=0.95,
            model="fixture",
            tokens="tok",
        )
        pred = dict(uids=self.uids, step=9, subject=self.sub)
        if mode in ev.ROI_MODES:
            gen.update(decoder="decoder")
            pred.update(decoder="decoder", v4_mode=mode, drop_roi=drop)
            if mode != "method_a":
                gen.update(subject=self.sub, variant=mode, drop_roi=drop, step=9)
        else:
            pred.update(ft_hash="ft")
            gen.update(ss_ft="ft")
            if mode == "shared":
                pred.update(v4_mode=mode)
        write_report(run / "gen/manifest.json", gen)
        write_report(run / "pred/manifest.json", pred)
        return run

    def invoke(self, *extra):
        args = [
            "evaluate_v4.py",
            "--config",
            str(self.cfg),
            "--root",
            str(self.root),
            "--subs",
            self.sub,
            "--steps",
            "9",
            "--device",
            "cpu",
            "--log-every",
            "0",
            "--gt-views",
            str(self.root / "gt_views"),
            "--gt-mesh",
            str(self.root / "gt_mesh"),
            "--verify-zip",
            *extra,
        ]
        with patch.object(sys, "argv", args), redirect_stdout(StringIO()):
            ev.main()

    def test_mode_selection_and_baseline_manifests(self):
        run = self.make_run()
        self.assertEqual(run.name, "method_a_step_9")
        self.assertEqual(ev.actual_mode(self.root, [self.sub], 9, "auto"), "method_a")
        for mode, folder in (("individual", "step_9"), ("shared", "shared_step_9")):
            baseline = self.make_run(mode)
            self.assertEqual(baseline.name, folder)
            self.assertEqual(
                ev.generation_metadata(baseline, self.sub, mode, 9, self.uids)["ss_ft"], "ft"
            )
        with self.assertRaisesRegex(ValueError, "Select --mode"):
            ev.actual_mode(self.root, [self.sub], 9, "auto")
        ablation = self.make_run(drop="LO1")
        self.assertEqual(ablation.name, "method_a_step_9_drop_LO1")
        self.assertEqual(ev.actual_mode(self.root, [self.sub], 9, "auto", "LO1"), "method_a")
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            ev.generation_metadata(ablation, self.sub, "method_a", 9, self.uids, "V1")
        gen = ev.read_json(run / "gen/manifest.json")
        write_report(run / "gen/manifest.json", dict(gen, decoder="stale"))
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            ev.generation_metadata(run, self.sub, "method_a", 9, self.uids)

    def fixture(self, mode="method_a"):
        run = self.make_run(mode, drop="V2")
        train = self.root / mode
        write(train / "train_log.csv", "step,seen_sub-0006\n9,72\n10,80\n")
        write_report(train / "manifest.json", {"mode": mode})
        write_report(train / "val_uids.json", ["a"])
        ext = run / "a12/external"
        write_report(ext / "manifest.json", {"iterations": 2})
        write_report(ext / "summary.json", {"n": 2, "rounds": [{"round": i} for i in range(3)]})
        gt = self.root / "gt_mesh"
        gt.mkdir()
        obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 3 4\nf 1 4 2\nf 2 4 3\n"
        with ZipFile(gt / "syn.zip", "w") as archive:
            for uid in self.uids:
                archive.writestr(f"syn/{uid}/models/model_normalized.obj", obj)
                write(run / "gen/meshes" / f"{uid}.obj", obj)
                write(ext / "round_2/meshes" / f"{uid}.obj", obj)
                for folder, value in (
                    (self.root / "gt_views", 100),
                    (ext / "round_0/render", 130),
                    (ext / "round_2/render", 105),
                ):
                    (folder / uid).mkdir(parents=True)
                    for i in range(6):
                        Image.new("RGB", (32, 32), (value + i,) * 3).save(folder / uid / f"{i}.png")
        return run

    def test_check_files_and_ordered_uids(self):
        run = self.fixture()
        self.invoke("--drop-roi", "V2", "--stage", "both", "--check-files")
        (report,) = (self.root / "evaluation_v4").glob("method_a_step_9_drop_V2_check_*")
        data = ev.read_json(report / "protocol.json")
        self.assertEqual(data["training"][self.sub]["seen"], "72")
        self.assertEqual(data["drop_roi"], "V2")
        self.assertEqual(data["test"], ["syn/x", "syn/y"])
        self.assertFalse((report / "summary.csv").exists())
        write(run / "gen/uids.txt", "y\nx\n")
        with self.assertRaisesRegex(ValueError, "ordered test list"):
            self.invoke("--drop-roi", "V2", "--check-files")

    def test_cd_check_without_decoder_or_trellis_and_reject_mixed_exports(self):
        run = self.fixture("cd")
        self.assertEqual(run.name, "cd_step_9_drop_V2")
        modules = ("inference", "train.v4_predict", "train.v4_decoder", "train.flow", "trellis")
        with patch.dict(sys.modules, dict.fromkeys(modules)):
            self.invoke("--drop-roi", "V2", "--stage", "both", "--check-files")
        (report,) = (self.root / "evaluation_v4").glob("cd_step_9_drop_V2_check_*")
        data = ev.read_json(report / "protocol.json")
        self.assertEqual(data["training"][self.sub]["seen"], "72")
        self.assertEqual(data["mode"], "cd")
        self.assertEqual(data["generated"][self.sub]["generation"]["variant"], "cd")
        path = run / "gen/manifest.json"
        gen = ev.read_json(path)
        for key, value in (
            ("variant", "c"),
            ("step", 8),
            ("subject", "sub-0001"),
            ("drop_roi", None),
            ("decoder", "stale"),
        ):
            write_report(path, dict(gen, **{key: value}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Inconsistent"):
                ev.generation_metadata(run, self.sub, "cd", 9, self.uids, "V2")

    def test_c_raw_does_not_require_a12_and_reports_incomplete_generation(self):
        run = self.fixture("c")
        self.assertEqual(run.name, "c_step_9_drop_V2")
        options = ("--mode", "c", "--drop-roi", "V2", "--check-files")
        (run / "a12/external/summary.json").unlink()
        with self.assertRaisesRegex(ValueError, "summary.json.*--stage raw"):
            self.invoke(*options)
        self.invoke(*options, "--stage", "raw")
        (run / "gen/meshes/x.obj").unlink()
        with self.assertRaisesRegex(ValueError, "Complete mesh generation.*--render-missing"):
            self.invoke(*options, "--stage", "raw")
        with self.assertRaisesRegex(ValueError, "gen/uids.txt.*sub-0001"):
            ev.actual_mode(self.root, [self.sub, "sub-0001"], 9, "auto", "V2")
        (run / "gen/uids.txt").unlink()
        with self.assertRaisesRegex(ValueError, "gen/uids.txt.*Complete mesh generation"):
            self.invoke(*options, "--stage", "raw")

    def test_c2_checks_separate_runs_and_disjoint_splits_without_training(self):
        run = self.fixture("c2")
        self.assertEqual(run.name, "c2_step_9_drop_V2")
        self.assertEqual(ev.actual_mode(self.root, [self.sub], 9, "auto", "V2"), "c2")
        self.make_run("c", drop="V2")
        with self.assertRaisesRegex(ValueError, "Select --mode"):
            ev.actual_mode(self.root, [self.sub], 9, "auto", "V2")
        options = ("--mode", "c2", "--drop-roi", "V2", "--stage", "both", "--check-files")
        modules = ("inference", "train.v4_predict", "train.v4_decoder", "train.flow", "trellis")
        with patch.dict(sys.modules, dict.fromkeys(modules)):
            self.invoke(*options)
        (report,) = (self.root / "evaluation_v4").glob("c2_step_9_drop_V2_check_*")
        data = ev.read_json(report / "protocol.json")
        self.assertEqual(data["training"][self.sub]["directory"], str(self.root / "c2"))
        self.assertEqual(data["generated"][self.sub]["generation"]["variant"], "c2")
        for path, field in (("pred/manifest.json", "v4_mode"), ("gen/manifest.json", "variant")):
            original = ev.read_json(run / path)
            write_report(run / path, {**original, field: "c"})
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "Inconsistent"):
                ev.generation_metadata(run, self.sub, "c2", 9, self.uids, "V2")
            write_report(run / path, original)
        write(self.data / "annotations/core_train_list.txt", "syn/a\nsyn/x\n")
        with self.assertRaisesRegex(ValueError, "Train and test UID lists overlap"):
            self.invoke(*options)

    @unittest.skipUnless(
        all(find_spec(m) for m in ("ot", "skimage", "trimesh")),
        "Optional evaluation dependencies",
    )
    def test_basic_metrics_without_class_predictions(self):
        self._check_basic_metrics("method_a")

    @unittest.skipUnless(
        all(find_spec(m) for m in ("ot", "skimage", "trimesh")),
        "Optional evaluation dependencies",
    )
    def test_c2_basic_metrics_without_class_predictions(self):
        self._check_basic_metrics("c2")

    def _check_basic_metrics(self, mode):
        self.fixture(mode)
        self.invoke(
            "--mode",
            mode,
            "--drop-roi",
            "V2",
            "--stage",
            "both",
            "--basic",
            "--samples",
            "32",
        )
        (report,) = (self.root / "evaluation_v4").glob("*_basic_*/summary.csv")
        with report.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["subject"] for row in rows], [self.sub, "MEAN"] * 2)
        self.assertGreater(float(rows[-1]["PSNR"]), float(rows[1]["PSNR"]))
        self.assertEqual(rows[-1]["CD_x100"], rows[1]["CD_x100"])
        self.assertNotIn("category_accuracy", rows[0])

    def test_holdout_brightness_and_dino_subset(self):
        import torch

        train, _ = split_for_v4(["a", "b", "c"], 1 / 3)
        frames = self.root / "frames"
        for uid, value in zip(train, (20, 100)):
            (frames / uid).mkdir(parents=True)
            Image.new("RGB", (4, 4), (value,) * 3).save(frames / uid / "0.png")
        self.assertEqual(preprocess.target_brightness(self.data, frames, hold=1 / 3), 60)
        args = SimpleNamespace(
            frames=frames,
            out=self.root / "tokens",
            limit=0,
            view=0,
            thr=235,
            uid_list=self.root / "uids.txt",
        )
        write(args.uid_list, train[0])
        pipe = SimpleNamespace(
            preprocess_image=lambda image: image,
            get_cond=lambda images: {"cond": torch.ones(1, *TOKEN_SHAPE)},
        )
        with redirect_stdout(StringIO()):
            preprocess.extract_targets(pipe, args)
        self.assertEqual([p.stem for p in args.out.glob("*.npy")], [train[0]])
        target = np.load(args.out / f"{train[0]}.npy")
        self.assertEqual(target.dtype, np.float16)
        self.assertEqual(target.shape, TOKEN_SHAPE)

    def test_stimulus_views_and_limit(self):
        with (
            patch.object(preprocess, "extract_stimulus") as extract,
            redirect_stdout(StringIO()),
        ):
            preprocess.prepare_frames(self.data, self.root, workers=1, eval_views=False, limit=1)
            extract.assert_called_once_with(
                "syn/a", data_root=self.data, out=self.root, views={0: 0}
            )
            extract.reset_mock()
            preprocess.prepare_frames(self.data, self.root, workers=1, eval_views=True)
            self.assertEqual(extract.call_count, 5)
            self.assertEqual(extract.call_args.kwargs["views"], {32 * i: i for i in range(6)})
            self.assertEqual(extract.call_args.args, ("syn/y",))


if __name__ == "__main__":
    unittest.main()
