"""Verify V15 on the active interpreter without weights, scans or a training job."""

from __future__ import annotations

import argparse
import importlib
import inspect
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
MODULES = (
    "prism",
    "preprocess",
    "train",
    "train.run_io",
    "train.g33_encoder",
    "train.g33_feat",
    "train.roi_masks",
    "train.roi_layers",
    "train.clip_block",
    "train.v4_sampling",
    "train.model",
    "train.v15_cli",
    "train.v15_model",
    "train.v15_cache",
    "train.v15_targets",
    "train.v15_train",
)


def verify(tests=False):
    expected = [
        name.replace(".", "/") + ("/__init__.py" if name == "train" else ".py") for name in MODULES
    ]
    if tests:
        expected.extend(
            "test/test_v15_" + name + ".py" for name in ("cache", "model", "targets", "training")
        )
    missing = [name for name in expected if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Restore these files from V14.11 and the V15 changes archive: " + ", ".join(missing)
        )
    print(f"[V15] project={ROOT} | python={sys.executable}")
    for name in ("numpy", "omegaconf", "torch", "torchvision", "timm"):
        lib = importlib.import_module(name)
        print("[OK]", name, lib.__version__)
    for module, path in zip(MODULES, expected):
        imported = importlib.import_module(module)
        if Path(imported.__file__).resolve() != (ROOT / path).resolve():
            raise ImportError(f"Wrong project for {module}: {imported.__file__}")
    from train.v15_cli import verify_imports

    verify_imports()
    import prism

    if "train.v15_cli" not in inspect.getsource(prism.main):
        raise ImportError("Install the V15 version of prism.py")
    for name, needed in (
        ("open_clip", "unless CLIP prototypes are supplied"),
        ("cv2", "for appearance from frames"),
    ):
        try:
            mod = importlib.import_module(name)
            print("[OK]", name, getattr(mod, "__version__", ""))
        except (ImportError, OSError, RuntimeError) as exc:
            print(f"[OPTIONAL] {name} required {needed}: {exc}")
    print(f"[OK] {len(MODULES)} local modules. Use v15 --check for your dataset and targets.")
    if tests:
        import torch

        torch.set_num_threads(min(2, torch.get_num_threads()))
        suite = unittest.defaultTestLoader.discover(str(ROOT / "test"), pattern="test_v15_*.py")
        if (
            not suite.countTestCases()
            or not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()
        ):
            raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--test", action="store_true", help="Also run offline CPU tests using synthetic data"
    )
    try:
        verify(p.parse_args().test)
    except (ImportError, OSError, RuntimeError) as exc:
        sys.exit(f"[V15 ERROR] {exc}")
