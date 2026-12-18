"""Build a separate ROI experiment from a working v4 YAML and training frames."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from preprocess import is_component, read_keys
from prism import Settings
from project_atlas import main as project_main
from train.roi_masks import build_subject, load_masks

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "mind3d_pp.yaml")
    parser.add_argument("--out-config", type=Path, default=Path("mind3d_roi.yaml"))
    parser.add_argument("--outputs", type=Path, help="New run folder, defaults to <v4 outputs>_roi")
    parser.add_argument("--subjects", nargs="+", help="Default: training.subjects from v4 YAML")
    parser.add_argument("--data-process", type=Path, default=ROOT / "geometry" / "data_process")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dlabel", type=Path, help="HCP-MMP fs_LR 32k CIFTI dense label")
    source.add_argument("--atlas-dir", type=Path, help="Existing subject-aligned atlas priors")
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--background-logit", type=float, default=0.0)
    args = parser.parse_args(argv)
    origin = Settings(args.config)
    cfg = origin.config
    subjects = args.subjects or origin.subjects.split(",")
    if len(set(subjects)) != len(subjects) or any(
        not is_component(s) or "," in s or s == "vc_roi" for s in subjects
    ):
        parser.error("Provide distinct subject folder names")
    destination = args.out_config.expanduser().resolve()
    if destination.exists():
        parser.error(f"Config already exists: {destination}. Reuse it or select --out-config.")
    outputs = (
        (args.outputs or origin.outputs.with_name(origin.outputs.name + "_roi"))
        .expanduser()
        .resolve()
    )
    if outputs == origin.outputs.resolve() or any(
        (outputs / stage / "model_latest.pt").is_file() for stage in ("s3", "a19")
    ):
        parser.error("Choose a separate --outputs without existing training checkpoints")
    data = origin.data.resolve()
    if not (data / "annotations/core_train_list.txt").is_file():
        parser.error(f"Check paths.data in the original YAML: {data}")
    masks = outputs / "roi_masks"
    if args.dlabel:
        atlas = outputs / "roi_atlas"
        project_main(
            [
                "--data-process",
                str(args.data_process),
                "--dlabel",
                str(args.dlabel),
                "--out",
                str(atlas),
                "--subjects",
                *subjects,
            ]
        )
    else:
        atlas = args.atlas_dir.expanduser().resolve()
    for sub in subjects:
        build_subject(data, atlas, masks, sub, tau=args.tau, background_logit=args.background_logit)
    load_masks(masks, subjects, read_keys(data, "train"))
    common = None
    for sub in subjects:
        with np.load(masks / f"{sub}.npz", allow_pickle=False) as f:
            keys = set(f["used_keys"].tolist())
            common = keys if common is None else common & keys
    if len(common) < 2:
        parser.error("Fewer than two reference UIDs shared across subjects")

    # Keep original training inputs and targets. Route training, inference and
    # evaluation to a new directory before serializing a fresh experiment YAML.
    cfg.use_environment = False
    paths = cfg.paths
    paths.data = str(data)
    paths.targets = str(origin.targets.resolve())
    paths.luma = str(origin.luma.resolve())
    for field in ("encoder", "encoders", "default_encoder", "gt_mesh", "gt_views"):
        if paths.get(field):
            paths[field] = str(Path(paths[field]).expanduser().resolve())
    for field in ("app_tgt", "bri_tgt"):
        if cfg.training.get(field):
            cfg.training[field] = str(Path(cfg.training[field]).expanduser().resolve())
    paths.outputs = str(outputs)
    paths.run = str(outputs / "inference")
    paths.prediction = None
    paths.names = None
    paths.meshes = "${paths.prediction}/meshes"
    paths.rendered = "${paths.prediction}/render"
    paths.checkpoint = str(outputs / "s3" / "model_final.pt")
    cfg.training.subjects = subjects
    if cfg.training.batch_size is not None and (
        cfg.training.batch_size < 2 or cfg.training.batch_size % len(subjects)
    ):
        cfg.training.batch_size = None
    cfg.training.roi_masks = str(masks)
    cfg.training.lam_subj = 0.0
    for stage in ("s3", "a19"):
        settings = cfg.training.stages[stage]
        settings.resume = False
        settings.init_from = None
        settings.val_every = 0
    if cfg.inference.subject not in subjects:
        cfg.inference.subject = subjects[0]
    cfg.inference.fmri_sub = None
    cfg.inference.film_off = False
    cfg.inference.perceptive = "keep"
    cfg.inference.split = "test"
    cfg.inference.list_file = None
    cfg.inference.save_tokens = True
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(OmegaConf.to_yaml(cfg, resolve=False))
    print(f"[ROI] {len(common)} shared training UIDs | config {destination}")
    print(f"[ROI] outputs {outputs}")
    return destination


if __name__ == "__main__":
    main()
