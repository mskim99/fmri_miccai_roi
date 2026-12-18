"""Run independent G33 conditioning, shared or individual V4 training, TRELLIS generation and A12."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from train import g33_inputs

from preprocess import is_component, read_keys
from train.run_io import fingerprint, record_run, write_report

CHAIN = "g33-v4-a12"
WORKERS = ("g33", "v4-encz", "v4", "v4-predict")
COMMANDS = (CHAIN, *WORKERS)
STAGES = ("g33", "v4", "gen", "a12")
TRAIN_OPTIONS = {
    "steps": int,
    "bs": int,
    "accum": int,
    "rank": int,
    "alpha": float,
    "lr": float,
    "tok_noise": float,
    "p_uncond": float,
    "seed": int,
    "hold": float,
    "val_every": int,
    "log_every": int,
    "save_every": int,
    "decoder_width": int,
    "decoder_lr": float,
    "sem_weight": float,
    "app_weight": float,
}


def _path(value):
    return Path(value).expanduser() if value else None


def add_commands(command, cfg, csv_option):
    v = cfg.config.v4
    chain = command(CHAIN, "G33 ROI Bank → V4 분기와 LoRA 학습 → gen → A12 밝기 보정")
    tokens = command("g33", "독립 G33 학습 참조 Bank 구성 및 ROI별 프로파일 추출")
    targets = command("v4-encz", "학습용 ShapeNet 복셀 준비 및 TRELLIS 형상 잠재값 추출")
    fit = command("v4", "개별 또는 공유 방식으로 ROI 두 분기와 TRELLIS 형상 LoRA 학습")
    predict = command("v4-predict", "V4의 두 분기로 시험 ROI 프로파일에서 TRELLIS 조건 예측")
    predict.add_argument("--steps", type=int, default=v.steps)
    predict.add_argument("--bs", type=int, default=v.g33_bs)
    predict.add_argument("--limit", type=int, default=0)
    fit.add_argument("--dino", type=Path, default=_path(cfg.config.g33.dino))
    for p in (chain, tokens, targets, fit, predict):
        p.add_argument("--out", type=Path, default=_path(v.out), help="공통 실험 루트")
        p.add_argument("--gpu", type=int, default=v.gpu)
        p.add_argument("--resume", action="store_true", help="완료한 토큰과 V4 학습 상태 재사용")
    tokens.add_argument(
        "--subs", "--subject", default=csv_option(v.subjects), help="Bank를 공유할 대상 피험자"
    )
    for p in (chain, fit, predict):
        p.add_argument(
            "--v4-mode",
            choices=("individual", "shared"),
            default=v.get("mode", "individual"),
            help="shared는 전체 피험자가 두 분기와 LoRA를 공유하고 ROI별 보정만 개별 학습",
        )
    fit.set_defaults(default_v4_subjects=csv_option(v.subjects))
    group = fit.add_mutually_exclusive_group()
    group.add_argument("--subject", help="개별 학습 피험자")
    group.add_argument("--subs", help="공유 학습 피험자 목록. 예시 sub-0001,sub-0006,sub-0007")
    predict.add_argument("--subject", default=csv_option(v.subjects).split(",")[0])
    for p in (tokens, targets, fit, predict):
        p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    for p in (chain, tokens):
        g33_inputs.options(p, cfg)
    chain.add_argument("--g33-device", choices=("cuda", "cpu"), default="cuda")
    tokens.add_argument("--hold", type=float, default=v.hold)
    tokens.add_argument("--bs", type=int, default=v.g33_bs)
    tokens.add_argument("--log-every", type=int, default=10)
    targets.add_argument("--bs", type=int, default=v.encz_bs)
    for p in (chain, targets, fit):
        p.add_argument(
            "--skip-corrupt-obj",
            action="store_true",
            help="ZIP 안에서 CRC 또는 압축 해제 오류가 난 OBJ만 V4에서 제외하고 기록",
        )
    for p in (chain, targets):
        p.add_argument("--voxels", type=Path, default=_path(v.voxels))
    for p in (chain, fit):
        p.add_argument("--z", type=Path, default=_path(v.z), help="기존 V4 zgt 폴더")
        for key, kind in TRAIN_OPTIONS.items():
            p.add_argument("--" + key.replace("_", "-"), type=kind, default=v[key])
        p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=v.grad_ckpt)
    chain.add_argument("--subs", default=csv_option(v.subjects), help="예시 sub-0001,sub-0006")
    chain.add_argument("--from-stage", choices=STAGES, default="g33")
    chain.add_argument("--to-stage", choices=STAGES, default="a12")
    chain.add_argument("--g33-bs", type=int, default=v.g33_bs)
    chain.add_argument("--encz-bs", type=int, default=v.encz_bs)
    chain.add_argument("--limit", type=int, default=0, help="gen과 A12 대상 수만 제한. 0은 전체")
    chain.add_argument(
        "--slat-text",
        default=v.slat_text,
        help="선택 사항. {subject}를 포함할 수 있는 프롬프트 JSON 경로",
    )


def configure(args, cfg):
    """Resolve all paths without opening data files, including in --dry-run."""
    if not args.out or args.gpu < 0 or args.bs < 1:
        raise ValueError("Specify a run root, nonnegative GPU index and positive batch size.")
    root = args.out.expanduser()
    args.data_root = cfg.data
    args.model = cfg.image_model
    args.trellis_repo = _path(cfg.config.trellis.repo)
    if getattr(args, "v4_mode", "individual") not in ("shared", "individual"):
        raise ValueError("v4.mode must be shared or individual.")
    joint = getattr(args, "v4_mode", None) == "shared"
    if args.command == "v4":
        if joint:
            if args.subject:
                raise ValueError("For shared training use --subs with two or more subjects.")
            args.subs = args.subs or args.default_v4_subjects
        else:
            if args.subs:
                raise ValueError(
                    "Use --v4-mode shared with --subs, or --subject for individual V4."
                )
            args.subject = args.subject or args.default_v4_subjects.split(",")[0]
        del args.default_v4_subjects
    multi = args.command in ("g33", CHAIN) or (args.command == "v4" and joint)
    if multi:
        args.subs = [s.strip() for s in args.subs.split(",")]
        if len(set(args.subs)) != len(args.subs):
            raise ValueError("Use distinct subjects in --subs.")
        args.out = root
    if args.command == CHAIN:
        stages = STAGES[STAGES.index(args.from_stage) : STAGES.index(args.to_stage) + 1]
        if not stages or args.limit < 0 or min(args.g33_bs, args.encz_bs) < 1:
            raise ValueError("Check stage order, batch sizes and --limit.")
        args.stages = list(stages)
        if "v4" in stages and not args.z:
            args.stages.insert(args.stages.index("v4"), "v4-encz")
    if args.command in ("g33", "v4", "v4-predict", CHAIN):
        subjects = args.subs if multi else [args.subject]
        if any(
            not is_component(s) or "," in s or s in ("zgt", "roi_bank", "v4_shared")
            for s in subjects
        ):
            raise ValueError("Use a subject folder name for each subject.")
    if joint and (args.command == "v4" or (args.command == CHAIN and "v4" in args.stages)):
        if len(args.subs) < 2:
            raise ValueError(
                "Shared V4 training needs at least two distinct --subs. Peers are bank-only."
            )
        # Fix the subject ID to adapter mapping also when resuming in a different CLI order.
        args.subs = sorted(args.subs)
    if args.command in (CHAIN, "v4"):
        positive = (
            args.steps,
            args.accum,
            args.rank,
            args.lr,
            args.alpha,
            args.val_every,
            args.log_every,
            args.decoder_lr,
        )
        if (
            not all(math.isfinite(x) and x > 0 for x in positive)
            or args.decoder_width < 2
            or not all(0 <= x < math.inf for x in (args.sem_weight, args.app_weight))
            or not 0 <= args.hold < 1
            or not 0 <= args.p_uncond < 1
            or not 0 <= args.tok_noise < math.inf
            or args.save_every < 0
            or not 0 <= args.seed < 2**32
        ):
            raise ValueError("Check V4 LoRA rank, learning rate, steps and training settings.")
        args.z = _path(args.z) or root / "zgt"
    if args.command in ("v4-encz", CHAIN):
        args.voxels = _path(args.voxels) or cfg.targets / "voxels"
    if args.command == "g33" or (args.command == CHAIN and "g33" in args.stages):
        if args.command == "g33":
            args.subject = args.subs[0]
        g33_inputs.configure(args, cfg)
    elif args.command == CHAIN:
        # Later stages need existing profiles and weights only, no access to ViT or masks.
        args.g33_mode = args.source = g33_inputs.source_name(args, cfg)
    if args.command == "g33":
        if args.source != "roi":
            if len(args.subs) != 1:
                raise ValueError("Select one subject for a standalone v9 comparison command.")
            args.out = root / args.subject / "g33"
    elif args.command == "v4-predict":
        if args.steps < 1 or args.limit < 0:
            raise ValueError("Use a positive --steps and nonnegative --limit.")
        subject = root / args.subject
        args.g33 = subject / "g33"
        args.v4 = _v4_dir(root, args, args.subject)
        args.out = _run_dir(subject, args) / "pred"
    elif args.command == "v4-encz":
        args.gt_mesh = _path(cfg.config.paths.gt_mesh)
        args.out = root / "zgt"
    elif args.command == "v4":
        if joint:
            args.shared_subjects = args.subs
            args.subject = ",".join(args.subs)
            args.g33_dirs = {sub: root / sub / "g33" for sub in args.subs}
        else:
            args.g33 = root / args.subject / "g33"
        args.dino = args.dino.expanduser()
        args.out = _v4_dir(root, args, args.subject)
    elif args.command == CHAIN:
        if joint and args.source != "roi":
            raise ValueError("Shared V4 needs --g33-mode roi with a common G33 Bank.")
        args.iterations = cfg.config.a12.iterations
        if args.source == "roi" and "gen" in args.stages:
            args.stages.insert(args.stages.index("gen"), "v4-predict")
        args.jobs = []
        for stage in args.stages:
            shared = (
                stage == "v4-encz"
                or (stage == "g33" and args.source == "roi")
                or (stage == "v4" and joint)
            )
            for sub in [None] if shared else args.subs:
                args.jobs.append(_job(args, stage, sub))


def _v4_dir(root, args, subject):
    return root / "v4_shared" if args.v4_mode == "shared" else root / subject / "v4"


def _run_dir(folder, args):
    prefix = "shared_" if args.v4_mode == "shared" else ""
    return folder / (f"{prefix}step_{args.steps}" + (f"_n{args.limit}" if args.limit else ""))


def _job(args, stage, subject):
    common = ["--out", args.out, "--gpu", args.gpu]
    resume = ["--resume"] if args.resume else []
    skip = ["--skip-corrupt-obj"] if args.skip_corrupt_obj else []
    if stage == "v4-encz":
        return [stage, *common, "--voxels", args.voxels, "--bs", args.encz_bs, "--resume", *skip]
    if stage == "g33":
        return [
            stage,
            *common,
            "--subs",
            subject or ",".join(args.subs),
            *g33_inputs.worker_options(args),
            "--bs",
            args.g33_bs,
            *resume,
        ]
    if stage == "v4":
        options = []
        for key in TRAIN_OPTIONS:
            options.extend(["--" + key.replace("_", "-"), getattr(args, key)])
        return [
            stage,
            *common,
            "--v4-mode",
            args.v4_mode,
            *(
                ["--subs", ",".join(args.subs)]
                if args.v4_mode == "shared"
                else ["--subject", subject]
            ),
            "--z",
            args.z,
            "--dino",
            args.dino,
            *options,
            *skip,
            "--grad-ckpt" if args.grad_ckpt else "--no-grad-ckpt",
            *resume,
        ]
    if stage == "v4-predict":
        return [
            stage,
            *common,
            "--v4-mode",
            args.v4_mode,
            "--subject",
            subject,
            "--steps",
            args.steps,
            "--bs",
            args.g33_bs,
            "--limit",
            args.limit,
            "--device",
            args.g33_device,
            *resume,
        ]
    folder = args.out / subject
    run = _run_dir(folder, args)
    meshes = run / "gen/meshes"
    if stage == "gen":
        cmd = [
            "gen",
            "--pred",
            run / "pred/tokens" if args.source == "roi" else folder / "g33/test/tokens",
            "--ss_ft",
            _v4_dir(args.out, args, subject) / f"ft_{args.steps}.pt",
            "--out",
            meshes,
            "--gen_names",
            run / "gen/uids.txt",
            "--limit",
            0,
            "--no-txt-ft",
            "--no-app-seed",
        ]
        if args.slat_text:
            cmd.extend(["--slat_text", _path(args.slat_text.replace("{subject}", subject))])
        return cmd
    return ["a12", "--glb", meshes, "--out", run / "a12", "--no-evaluate", "--gpu", args.gpu]


def _split_uids(root):
    splits = [[key.split("/")[1] for key in read_keys(root, s)] for s in ("train", "test")]
    overlap = set(splits[0]).intersection(splits[1])
    if overlap:
        raise ValueError(f"Train/test UID overlap: {min(overlap)}")
    return splits


def _annotation_hash(root):
    return fingerprint(root / f"annotations/core_{s}_list.txt" for s in ("train", "test"))


def _prepare(args):
    from train.v4_targets import encode_v4_targets, valid_v4_target
    from train.v4_voxels import prepare_voxels

    train, _ = _split_uids(args.data_root)
    if args.out.resolve() == args.voxels.resolve():
        raise ValueError("Choose separate voxel and V4 target directories.")
    record_run(
        args.out,
        {
            "model": args.model,
            "splits": _annotation_hash(args.data_root),
            "voxels": str(args.voxels.resolve()),
        },
    )
    cached = {u for u in train if args.resume and valid_v4_target(args.out / f"{u}.npy")}
    failures = prepare_voxels(args, cached_latents=cached) if len(cached) < len(train) else []
    skipped = {item["uid"] for item in failures}
    report = args.out / "skipped_objs.json"
    if failures or report.exists() or args.skip_corrupt_obj:
        write_report(
            report,
            {
                "format": "v4-zip-obj-v1",
                "splits": _annotation_hash(args.data_root),
                "total": len(train),
                "kept": len(train) - len(skipped),
                "skipped": failures,
            },
        )
        print(
            f"[V4] 형상 대상 {len(train) - len(skipped)}/{len(train)} | 제외 {len(skipped)}개 | {report}",
            flush=True,
        )
    encode_v4_targets(args, excluded=skipped)


def _skipped_uids(args):
    """Share one explicit exclusion list across subjects, including --z and resume."""
    report = args.z / "skipped_objs.json"
    if not report.exists():
        return set()
    data = json.loads(report.read_text(encoding="utf-8"))
    keys = set(read_keys(args.data_root, "train"))
    try:
        rows = data["skipped"]
        skipped = {r["uid"] for r in rows}
        valid = (
            data["format"] == "v4-zip-obj-v1"
            and data["splits"] == _annotation_hash(args.data_root)
            and data["total"] == len(keys)
            and data["kept"] == len(keys) - len(skipped)
            and len(skipped) == len(rows)
            and all(
                f"{r['synset']}/{r['uid']}" in keys and r["cause"] in ("crc32", "deflate")
                for r in rows
            )
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid V4 exclusion report: {report}") from exc
    if not valid:
        raise ValueError(f"Inconsistent V4 exclusion report: {report}")
    if skipped and not args.skip_corrupt_obj:
        raise ValueError(
            f"V4 exclusions in {report}. Use --skip-corrupt-obj or repair and rerun v4-encz."
        )
    if skipped and any((args.z / f"{u}.npy").is_file() for u in skipped):
        raise ValueError(
            f"An excluded latent is present. Rerun v4-encz --resume to refresh {report}."
        )
    return skipped


def _check_source(root, hold=None, *, data=None):
    path = root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Run independent g33 first or import --tokens-root. Missing {path}"
        )
    meta = json.loads(path.read_text(encoding="utf-8"))
    if (meta.get("format"), meta.get("source")) not in {
        ("g33-roi-v1", "roi"),
        ("g33-independent-v1", "retrieval"),
        ("g33-independent-v1", "torchscript"),
        ("g33-independent-v1", "tokens"),
    }:
        raise ValueError(f"Different G33 format in {root}. Start G33 with a fresh --out.")
    if data is not None and (
        meta.get("subject") != root.parent.name or meta.get("splits") != _annotation_hash(data)
    ):
        raise ValueError(
            f"G33 subject or train/test annotations changed in {root}. Choose a new --out."
        )
    if hold is not None and meta.get("source") in ("roi", "retrieval") and meta.get("hold") != hold:
        raise ValueError("Keep --hold identical for G33 and V4. Use a new --out.")

    return meta


def _shared_sources(folders, hold, data):
    """A given profile column must mean the same object in all subjects."""
    from train.roi_masks import ROI_NAMES

    first = None
    for sub, folder in folders.items():
        meta = _check_source(folder, hold, data=data)
        if (
            meta["source"] != "roi"
            or meta.get("roi_names") != list(ROI_NAMES)
            or not meta.get("bank")
            or not meta.get("refs")
            or not set(folders).issubset(meta.get("peers", []))
        ):
            raise ValueError(
                f"Shared V4 needs one G33 ROI Bank containing every --subs subject. Check {sub}."
            )
        if first is not None and any(
            meta[k] != first[k] for k in ("bank", "refs", "peers", "splits")
        ):
            raise ValueError(
                f"Inconsistent G33 Bank or reference order for {sub}. Run G33 together."
            )
        first = meta
    return first


def _fit(args, cfg, invoke):
    from train.v4_train import train_v4

    train, _ = _split_uids(args.data_root)
    joint = args.v4_mode == "shared"
    if joint:
        meta = _shared_sources(args.g33_dirs, args.hold, args.data_root)
        args.g33_hash = {
            sub: fingerprint([d / "manifest.json"]) for sub, d in args.g33_dirs.items()
        }
    else:
        meta = _check_source(args.g33, args.hold, data=args.data_root)
        args.g33_hash = fingerprint([args.g33 / "manifest.json"])
    args.profiles = None
    profile_hash = None
    print(f"[V4] {args.subject} | 입력 자료 및 형상 잠재값 확인 중", flush=True)
    if not args.z.is_dir():
        raise FileNotFoundError(f"Missing {args.z}. Run v4-encz or supply --z.")
    args.excluded_uids = _skipped_uids(args)
    train = [uid for uid in train if uid not in args.excluded_uids]
    if not train:
        raise ValueError("No usable V4 training objects remain after ZIP exclusions.")
    if meta["source"] == "roi":
        args.refs = meta["refs"]

        def profile_digest(folder):
            return fingerprint(folder / f"{u}.npy" for u in train)

        if joint:
            args.profiles = {sub: d / "train/profiles" for sub, d in args.g33_dirs.items()}
            profile_hash = {sub: profile_digest(d) for sub, d in args.profiles.items()}
        else:
            args.profiles = args.g33 / "train/profiles"
            profile_hash = profile_digest(args.profiles)
        args.tokens = args.dino
        # These are labels for V4, including optional validation. No test stimulus is used.
        token_hash = g33_inputs._training_dino(
            args,
            cfg,
            [
                key
                for key in read_keys(args.data_root, "train")
                if key.split("/")[1] not in args.excluded_uids
            ],
            invoke,
        )
    else:
        args.tokens = args.g33 / "train/tokens"
        token_hash = fingerprint(args.tokens / f"{u}.npy" for u in train)
    record_run(
        args.out,
        {
            "subject": args.subject,
            "model": args.model,
            "splits": _annotation_hash(args.data_root),
            "g33": args.g33_hash,
            "source": meta["source"],
            "tokens": token_hash,
            "profiles": profile_hash,
            **(
                {"mode": "shared", "subjects": args.shared_subjects, "bank": meta["bank"]}
                if joint
                else {}
            ),
            "z": fingerprint(args.z / f"{u}.npy" for u in train),
            **({"excluded_uids": sorted(args.excluded_uids)} if args.excluded_uids else {}),
            **{
                k: getattr(args, k)
                for k in TRAIN_OPTIONS
                if k not in ("steps", "log_every", "val_every", "save_every")
            },
        },
    )
    train_v4(args)


def _get(job, option):
    return job[job.index(option) + 1]


def _check_meshes(folder, uids):
    actual = {
        p.stem for p in folder.glob("*/*.glb") if p.parent.name == p.stem and p.stat().st_size
    }
    if actual != set(uids):
        raise ValueError(
            f"GLB UID mismatch in {folder}: missing={sorted(set(uids) - actual)[:3]}, "
            f"unexpected={sorted(actual - set(uids))[:3]}"
        )


def _generate(job, args, cfg, uids, invoke):
    tokens, weights = _get(job, "--pred"), _get(job, "--ss_ft")
    if args.source == "roi":
        from train.v4_predict import verify_predictions

        verify_predictions(tokens.parent, weights, uids)
    else:
        meta = _check_source(tokens.parents[1], data=args.data_root)
        if meta["source"] != args.source:
            raise ValueError("The requested G33 source differs from the cached conditions.")
    root = _get(job, "--out").parent
    prompt = _get(job, "--slat_text") if "--slat_text" in job else None
    if not weights.is_file():
        raise FileNotFoundError(f"Missing merged V4 checkpoint {weights}. Run v4 first.")
    if prompt:
        prompts = json.loads(prompt.read_text(encoding="utf-8"))
        for uid in uids:
            if not isinstance(prompts.get(uid), str) or not prompts[uid].strip():
                raise ValueError(f"Missing text prompt for {uid} in {prompt}")
    tr = cfg.config.trellis
    record_run(
        root,
        {
            "uids": uids,
            "model": args.model,
            "seed": tr.seed,
            "texture_size": tr.texture_size,
            "simplify": tr.simplify,
            "ss_ft": fingerprint([weights]),
            "tokens": fingerprint(tokens / f"{uid}.npy" for uid in uids),
            "text": cfg.text_model if prompt else None,
            "prompts": fingerprint([prompt]) if prompt else None,
        },
    )
    _get(job, "--gen_names").write_text("\n".join(uids) + "\n", encoding="utf-8")
    invoke(job, cfg, gpu=True, gpu_id=args.gpu)
    _check_meshes(root / "meshes", uids)


def execute(args, cfg, invoke):
    if args.command == "g33":
        return g33_inputs.extract(args, cfg, invoke)
    if args.command == "v4-encz":
        return _prepare(args)
    if args.command == "v4":
        return _fit(args, cfg, invoke)
    if args.command == "v4-predict":
        from train.v4_predict import predict

        meta = _check_source(args.g33, data=args.data_root)
        return predict(args, meta)
    train, test = _split_uids(args.data_root)
    uids = test[: args.limit or None]
    print(
        f"[PIPELINE] {' → '.join(args.stages)} | train {len(train)} | test {len(uids)} "
        f"| GPU {args.gpu} | {args.out}",
        flush=True,
    )
    if args.v4_mode == "shared" and "v4" in args.stages:
        print(
            f"[V4 SHARED] {len(args.subs)}명 | 총 {args.steps} steps | 전체 배치 {args.bs} × 누적 {args.accum}",
            flush=True,
        )
    if args.from_stage == "v4" and args.v4_mode == "shared":
        _shared_sources({s: args.out / s / "g33" for s in args.subs}, args.hold, args.data_root)
    elif args.from_stage == "v4":
        for sub in args.subs:
            meta = _check_source(args.out / sub / "g33", args.hold, data=args.data_root)
            if args.source != meta["source"]:
                raise ValueError(
                    f"Expected {args.source} G33 profiles for {sub}. Check --out and --g33-mode."
                )
    if "v4" in args.stages:
        if "v4-encz" not in args.stages:
            excluded = _skipped_uids(args)
            for uid in train:
                if uid in excluded:
                    continue
                latent = args.z / f"{uid}.npy"
                if not latent.is_file():
                    raise FileNotFoundError(f"Missing V4 training latent {latent}. Check --z.")
        if not args.resume:
            for prior in {_v4_dir(args.out, args, s) for s in args.subs}:
                if (prior / "train_log.csv").exists() or (prior / "state_latest.pt").exists():
                    raise FileExistsError(
                        f"Existing V4 run in {prior}. Use --resume or another --out."
                    )
    if "a12" in args.stages:
        frames = _path(cfg.config.paths.gt_views)
        if not frames:
            raise ValueError("Set paths.gt_views to the training stimulus frames for A12.")
        for uid in train:
            frame = frames / uid / f"{cfg.config.a12.view}.png"
            if not frame.is_file():
                raise FileNotFoundError(f"Missing A12 training frame {frame}. Run prism.py frames.")
    results = {}
    for i, job in enumerate(args.jobs, 1):
        stage = job[0]
        print(f"[PIPELINE {i}/{len(args.jobs)}] {' '.join(map(str, job))}", flush=True)
        if stage in WORKERS:
            local = stage in ("g33", "v4-predict")
            cpu = local and _get(job, "--device") == "cpu"
            invoke(job, cfg, gpu=not local, gpu_id=None if cpu else args.gpu)
        elif stage == "gen":
            _generate(job, args, cfg, uids, invoke)
        else:
            raw = _get(job, "--glb")
            _check_meshes(raw, uids)
            # A12 selects the rendering GPU inside render_job, only once.
            invoke(job, cfg)
            root = _get(job, "--out") / "external"
            final = root / f"round_{args.iterations}/meshes"
            _check_meshes(final, uids)
            report = json.loads((root / "summary.json").read_text(encoding="utf-8"))
            sub = raw.parents[2].name
            results[sub] = {"meshes": final, "summary": root / "summary.json"}
            print(
                f"[A12] {sub} | 밝기 MAE {report['rounds'][0]['mae']:.3f} → "
                f"{report['rounds'][-1]['mae']:.3f} | {final}",
                flush=True,
            )
    if results:
        summary = "last_run_shared.json" if args.v4_mode == "shared" else "last_run.json"
        write_report(args.out / summary, results)
    print(f"[PIPELINE] 완료 | {args.out}", flush=True)
