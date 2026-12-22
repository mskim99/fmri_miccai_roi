"""Check 13-class semantic predictions independently of TRELLIS and rendered-view scores."""

import argparse
from pathlib import Path

import numpy as np

import prism
from preprocess import SYN, is_component, read_keys
from train.run_io import run_path
from train.v4_predict import verify_predictions


def score_logits(path, keys):
    """Reject incomplete exports and shifted class or UID order before computing top-1."""
    categories, uids = zip(*(key.split("/") for key in keys))
    with np.load(path, allow_pickle=False) as saved:
        if list(saved["classes"]) != SYN or list(saved["uids"]) != list(uids):
            raise ValueError(f"Category or UID order differs from the test annotations at {path}")
        logits = saved["logits"]
    if logits.shape != (len(keys), len(SYN)) or not np.isfinite(logits).all():
        raise ValueError(f"Expected one finite {len(SYN)}-category prediction per UID at {path}")
    labels = np.array([SYN.index(s) for s in categories])
    return int(np.count_nonzero(logits.argmax(1) == labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=prism.DEFAULT)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--steps", type=int, default=4000)
    args = parser.parse_args()
    cfg = prism.Settings(args.config)
    root = (args.root or cfg.output_root("v144b")).expanduser().resolve()
    subjects = [s.strip() for s in prism.csv_option(cfg.config.method_cd.subjects).split(",")]
    if not all(map(is_component, subjects)) or len(set(subjects)) != len(subjects):
        raise ValueError("Use distinct subject names")
    keys = read_keys(cfg.data, "test")
    uids = [key.split("/")[1] for key in keys]
    weights = root / "v144b" / f"decoder_{args.steps}.pt"
    print(f"[V14-4B] {len(SYN)}-class semantic top-1 | step {args.steps} | {root}")
    hits = []
    for sub in subjects:
        folder = run_path(root, sub, "v144b", args.steps) / "pred"
        if not (folder / "ready.json").is_file():
            raise FileNotFoundError(
                f"Missing predictions at {folder}. Run bash run_v144b.sh predict"
            )
        verify_predictions(folder, weights, uids)
        correct = score_logits(folder / "analysis.npz", keys)
        hits.append(correct)
        print(f"[{sub}] {correct}/{len(keys)}  {correct / len(keys):.2%}")
    print(f"[MEAN] {np.mean(hits) / len(keys):.2%}")


if __name__ == "__main__":
    main()
