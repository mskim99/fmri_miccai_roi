"""Check 13-class semantic predictions independently of TRELLIS and rendered-view scores."""

import argparse
from pathlib import Path

import numpy as np

import prism
from preprocess import SYN, is_component, read_keys
from analysis.inputs import read_logits, verify_export
from train.run_io import SEMANTIC_LABELS, SEMANTIC_VARIANTS, run_path


def score_logits(path, keys, mode="v146ab"):
    """Reject incomplete exports and shifted class or UID order before computing top-1."""
    categories, uids = zip(*(key.split("/") for key in keys))
    logits = read_logits(path, list(uids), mode)
    labels = np.array([SYN.index(s) for s in categories])
    return int(np.count_nonzero(logits.argmax(1) == labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=prism.DEFAULT)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--mode", choices=SEMANTIC_VARIANTS, default=None)
    args = parser.parse_args()
    cfg = prism.Settings(args.config)
    mode = args.mode or cfg.config.method_cd.variant
    root = (args.root or cfg.output_root(mode)).expanduser().resolve()
    subjects = [s.strip() for s in prism.csv_option(cfg.config.method_cd.subjects).split(",")]
    if not all(map(is_component, subjects)) or len(set(subjects)) != len(subjects):
        raise ValueError("Use distinct subject names")
    keys = read_keys(cfg.data, "test")
    uids = [key.split("/")[1] for key in keys]
    weights = root / mode / f"decoder_{args.steps}.pt"
    print(f"[{SEMANTIC_LABELS[mode]}] {len(SYN)}-class semantic top-1 | step {args.steps} | {root}")
    hits = []
    for sub in subjects:
        folder = run_path(root, sub, mode, args.steps) / "pred"
        if not (folder / "ready.json").is_file():
            raise FileNotFoundError(
                f"Missing predictions at {folder}. Run v4-predict --variant {mode}"
            )
        verify_export(folder, weights, uids, mode, args.steps, sub, None)
        correct = score_logits(folder / "analysis.npz", keys, mode)
        hits.append(correct)
        print(f"[{sub}] {correct}/{len(keys)}  {correct / len(keys):.2%}")
    print(f"[MEAN] {np.mean(hits) / len(keys):.2%}")


if __name__ == "__main__":
    main()
