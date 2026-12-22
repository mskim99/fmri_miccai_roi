"""Configurations used as both the local YAML and the explicitly selected file."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import prism


class ConfigDefaultsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.server = self.root / "mind3d_pp.yaml"
        default = patch.object(prism, "DEFAULT", self.server)
        default.start()
        self.addCleanup(default.stop)
        self.paths = f"paths:\n  outputs: {self.root}/outputs\n"

    def options(self, *argv):
        cfg, opts = prism._options(list(argv))
        plan = prism.configure(cfg, opts)
        return opts, plan

    def test_local_missing_out_dry_run_and_cli_override(self):
        data = self.paths + "method_cd:\n  variant: cd\n  steps: 73\n"
        self.server.write_text(data)
        a, plan = self.options("--dry-run", "g33-v4-a12", "--to-stage", "v4")
        self.assertEqual(plan, ["g33", "clip", "dino", "shapes", "v4"])
        self.assertEqual((a.steps, a.bs, a.accum), (73, 3, 8))
        self.assertEqual(a.out, self.root / "outputs/roi_prism_v14")
        a, _ = self.options("v4", "--config", str(self.server), "--out", str(self.root / "run"))
        self.assertEqual(a.out, self.root / "run")
        self.assertEqual(self.server.read_text(), data)
        self.assertFalse(a.out.exists())

    def test_missing_or_empty_output_for_evaluator(self):
        for fragment in ("", "  out: null", "  out: ''", "  out: ???", "  variant: c"):
            with self.subTest(fragment=fragment):
                self.server.write_text(self.paths + f"method_cd:\n{fragment}\n")
                c = prism.Settings(self.server).config
                self.assertEqual(c.method_cd.out, str(self.root / "outputs/roi_prism_v14"))

    def test_explicit_yaml_and_cli_precedence(self):
        self.server.write_text(self.paths + "method_cd:\n  out: ${paths.outputs}/local\n")
        external = self.root / "alt.yaml"
        external.write_text(self.paths + "method_cd:\n  out: ${paths.outputs}/selected\n")
        a, _ = self.options("v4-predict")
        self.assertEqual(a.out, self.root / "outputs/local")
        a, _ = self.options("--config", str(external), "v4-predict")
        self.assertEqual(a.out, self.root / "outputs/selected")
        a, _ = self.options(
            "v4-predict", "--config", str(external), "--out", str(self.root / "cli")
        )
        self.assertEqual(a.out, self.root / "cli")

    def test_external_config_cannot_inherit_local_output(self):
        self.server.write_text(self.paths + "method_cd:\n  out: /private/experiment\n")
        selected = self.root / "separate.yaml"
        selected.write_text(f"paths:\n  workspace: {self.root}/isolated\nmethod_cd:\n  steps: 50\n")
        opts, _ = self.options("--config", str(selected), "v4")
        self.assertEqual(opts.out, self.root / "isolated/outputs/roi_prism_v14")

    def test_local_v12_yaml_cannot_redirect_training_into_baseline(self):
        old = self.root / "previous"
        self.server.write_text(self.paths + f"method_a:\n  out: {old}\n  hold: 0.1\n")
        a, _ = self.options("v4")
        self.assertEqual(a.hold, 0.1)
        self.assertEqual(a.out, self.root / "outputs/roi_prism_v14")
        with self.assertRaisesRegex(ValueError, "v11/v12"):
            self.options("v4", "--out", str(old))
