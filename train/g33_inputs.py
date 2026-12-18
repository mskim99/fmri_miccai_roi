"""Standalone G33 input selection, train-only DINO preparation and cache metadata."""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory

from omegaconf import OmegaConf

from train.g33_feat import input_lists, extract_g33
from preprocess import is_component
from train.run_io import fingerprint, record_run


def options(p, cfg):
    g = cfg.config.g33
    p.add_argument(
        "--g33-mode",
        choices=("roi", "retrieval", "tokens", "torchscript"),
        help="roi는 독립 ROI Bank, retrieval은 v9 비교 실험",
    )
    masks = p.add_mutually_exclusive_group()
    masks.add_argument("--atlas-dir", type=Path, help="피험자 좌표에 정합된 atlas 폴더")
    masks.add_argument("--roi-masks", type=Path, help="피험자별로 이미 계산한 soft mask 폴더")
    p.add_argument("--mask-tau", type=float, default=g.mask_tau)
    p.add_argument("--peers", help="추가 Bank 피험자. 예시 sub-0006,sub-0007")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--g33-encoder", help="동결 fMRI ViT 가중치. {subject} 치환 지원")
    source.add_argument("--g33-model", help="독립 TorchScript 모델. {subject} 치환 지원")
    source.add_argument("--tokens-root", type=Path, help="독립 조건 토큰 입력 루트")
    p.add_argument("--dino", type=Path, default=Path(g.dino).expanduser())
    p.add_argument("--neighbors", type=int, default=g.neighbors)
    p.add_argument("--temperature", type=float, default=g.temperature)


def source_name(args, cfg):
    """Only an explicit comparison mode or CLI input may opt out of the ROI graph."""
    supplied = "tokens" if args.tokens_root else "torchscript" if args.g33_model else None
    if supplied and args.g33_mode and args.g33_mode != supplied:
        raise ValueError("Conflicting --g33-mode and external G33 input.")
    mode = supplied or args.g33_mode or cfg.config.g33.mode
    if mode not in ("roi", "retrieval", "tokens", "torchscript"):
        raise ValueError("Invalid g33.mode. Use roi for ROI Bank matching.")
    if mode != "roi" and (args.peers or args.atlas_dir or args.roi_masks):
        raise ValueError("ROI options require --g33-mode roi.")
    if mode in ("tokens", "torchscript") and args.g33_encoder:
        raise ValueError("External tokens and TorchScript cannot use --g33-encoder.")
    return mode


def configure(args, cfg):
    g = cfg.config.g33
    args.g33_mode = args.source = source_name(args, cfg)
    if args.source == "tokens":
        if not (args.tokens_root or g.tokens_root):
            raise ValueError("Set --tokens-root to use external tokens.")
        args.tokens_root = Path(args.tokens_root or g.tokens_root).expanduser()
    elif args.source == "torchscript":
        args.g33_model = args.g33_model or g.model
        if not args.g33_model:
            raise ValueError("Set --g33-model to use a TorchScript decoder.")
    else:
        args.g33_encoder = args.g33_encoder or g.encoder
        if not args.g33_encoder:
            if cfg.encoder and cfg.encoders:
                raise ValueError("Choose paths.encoder or paths.encoders.")
            if cfg.encoders:
                args.g33_encoder = str(Path(cfg.encoders) / "sub{number}_encoder.pt")
            else:
                args.g33_encoder = cfg.encoder or cfg.config.paths.default_encoder
        if not args.g33_encoder:
            raise ValueError("Supply --g33-encoder, --g33-model or --tokens-root.")
        if args.source == "retrieval" and (
            args.neighbors < 1 or not 0 < args.temperature < math.inf
        ):
            raise ValueError("Set positive --neighbors and --temperature.")
        args.dino = args.dino.expanduser()
    if args.source == "roi":
        if not 0 < args.mask_tau < math.inf:
            raise ValueError("Use a positive finite mask temperature.")
        args.tau = args.mask_tau
        extra = args.peers if args.peers is not None else (g.peers or [])
        if isinstance(extra, str):
            extra = [s.strip() for s in extra.split(",") if s.strip()]
        if any(not is_component(s) or "," in s for s in extra):
            raise ValueError("Use subject folder names in --peers.")
        args.peers = sorted(set(args.subs).union(extra))
        if not args.atlas_dir and not args.roi_masks:
            if g.atlas_dir and g.roi_masks:
                raise ValueError("Choose either g33.atlas_dir or g33.roi_masks.")
            args.atlas_dir = Path(g.atlas_dir) if g.atlas_dir else None
            args.roi_masks = Path(g.roi_masks) if g.roi_masks else None
        if args.atlas_dir:
            args.atlas_dir = args.atlas_dir.expanduser()
        else:
            args.roi_masks = (args.roi_masks or cfg.outputs / "roi_masks").expanduser()
        args.bank_dir = args.out / "roi_bank"
        args.encoders = {sub: _subject_path(args.g33_encoder, sub) for sub in args.peers}
        return
    if args.command == "g33":
        if args.source == "tokens":
            args.device = "cpu"
        elif args.source == "torchscript":
            args.model_path = _subject_path(args.g33_model, args.subject)
        else:
            args.encoder = _subject_path(args.g33_encoder, args.subject)


def _subject_path(pattern, subject):
    return Path(
        str(pattern).replace("{subject}", subject).replace("{number}", subject[-2:])
    ).expanduser()


def worker_options(args):
    if args.source == "roi":
        masks = (
            ["--atlas-dir", args.atlas_dir] if args.atlas_dir else ["--roi-masks", args.roi_masks]
        )
        return [
            "--g33-mode",
            "roi",
            "--g33-encoder",
            args.g33_encoder,
            *masks,
            "--mask-tau",
            args.tau,
            "--peers",
            ",".join(args.peers),
            "--hold",
            args.hold,
            "--device",
            args.g33_device,
        ]
    if args.source == "tokens":
        return ["--tokens-root", args.tokens_root, "--device", "cpu"]
    if args.source == "torchscript":
        return ["--g33-model", args.g33_model, "--device", args.g33_device]
    return [
        "--g33-mode",
        "retrieval",
        "--g33-encoder",
        args.g33_encoder,
        "--dino",
        args.dino,
        "--neighbors",
        args.neighbors,
        "--temperature",
        args.temperature,
        "--hold",
        args.hold,
        "--device",
        args.g33_device,
    ]


def _training_dino(args, cfg, refs, invoke):
    files = [args.dino / (key.split("/")[1] + ".npy") for key in refs]
    missing = [path.stem for path in files if not path.is_file()]
    if missing:
        prep = cfg.config.preprocessing
        frames = Path(cfg.config.paths.gt_views).expanduser()
        for uid in missing:
            image = frames / uid / f"{prep.view}.png"
            if not image.is_file():
                raise FileNotFoundError(
                    f"Missing DINO training image {image}. Supply --dino or run frames."
                )
        print(f"[DINO] 학습용 DINO 토큰 부족 {len(missing)}개 | 대상 UID만 추출", flush=True)
        with TemporaryDirectory(prefix="g33-dino-") as folder:
            names = Path(folder) / "train_uids.txt"
            names.write_text("\n".join(missing) + "\n", encoding="utf-8")
            # The G33 worker already has the selected CUDA visibility.
            invoke(
                [
                    "dino",
                    "--uid-list",
                    names,
                    "--frames",
                    frames,
                    "--out",
                    args.dino,
                    "--limit",
                    0,
                    "--device",
                    args.device,
                ],
                cfg,
                gpu=prep.dino_backend == "trellis",
            )
    return fingerprint(files)


def extract(args, cfg, invoke):
    if args.source == "roi":
        from train.g33_bank import run_g33

        args.encoder_config = cfg.config.model.params.fmri_encoder_config
        return run_g33(args)
    print(f"[G33] v9 비교 경로 {args.source} | ROI Bank 생략", flush=True)
    splits, refs = input_lists(args)
    print(f"[G33] {args.subject} | 독립 조건 추출 | {args.source} | {args.device}", flush=True)
    meta = {
        "format": "g33-independent-v1",
        "subject": args.subject,
        "source": args.source,
        "splits": fingerprint(
            args.data_root / "annotations" / f"core_{s}_list.txt" for s in splits
        ),
    }
    if args.source == "tokens":
        root = args.tokens_root / args.subject
        if root.resolve() == args.out.resolve():
            raise ValueError("Keep imported G33 tokens separate from --out.")
        meta["tokens"] = fingerprint(
            root / s / "tokens" / (key.split("/")[1] + ".npy")
            for s, keys in splits.items()
            for key in keys
        )
    else:
        import torch

        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA unavailable for G33. Use g33 --device cpu or --g33-device cpu.")
        scans = args.data_root / args.subject / "npy_data"
        meta["scans"] = str(scans.resolve())
        meta["revisions"] = [
            (scans / f"{key}.npy").stat().st_mtime_ns for keys in splits.values() for key in keys
        ]
        if args.source == "torchscript":
            meta["model"] = fingerprint([args.model_path])
        else:
            args.encoder_config = cfg.config.model.params.fmri_encoder_config
            if not args.encoder.is_file():
                raise FileNotFoundError(
                    f"Missing pretrained fMRI ViT {args.encoder}. "
                    "Set --g33-encoder, --g33-model or --tokens-root."
                )
            meta.update(
                encoder=fingerprint([args.encoder]),
                config=OmegaConf.to_container(args.encoder_config, resolve=True),
                hold=args.hold,
                neighbors=args.neighbors,
                temperature=args.temperature,
                dino=_training_dino(args, cfg, refs, invoke),
            )
    record_run(args.out, meta)
    return extract_g33(args)
