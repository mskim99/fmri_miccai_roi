"""S-3 학습과 최종 가중치 기반 추론용 Bank 재구성."""

from __future__ import annotations

# Also support running this file directly from a checkout.
if __name__ == "__main__" and not __package__:
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))


import sys
from collections import deque
from types import SimpleNamespace

import torch

from train import common
from train.model import Prism, autocast, build_from_ckpt
from train.model_s3 import S3Model
from preprocess import SYN, read_keys


def build_model(data, args):
    """training.roi_masks가 지정되어 있으면 ROI 모델을 사용합니다."""
    kwargs = dict(
        encoder=data.encoders,
        n_classes=len(SYN),
        n_subjects=len(data.subjects),
        bank=len(data.dataset.keys),
        bank_c=args.bank_c,
        bank_lam=args.bank_lam,
    )
    if data.masks is not None:
        return S3Model(
            **kwargs,
            roi_masks=data.masks,
            n_query=args.roi_queries,
            decoder_dim=args.roi_decoder_dim,
        ).to(args.device)

    # training.roi_masks가 비어 있으면 기존 Prism 경로를 사용합니다.
    return Prism(**kwargs, match_in="bank", bank_temp=False).to(args.device)


def batch_losses(model, batch, args):
    """모델 순전파와 개별 손실을 계산한 뒤 이 단계의 가중치를 적용합니다."""
    b = {k: v.to(args.device, non_blocking=True) for k, v in batch.items()}
    b["prototypes"] = model.prototypes
    # 학습 시 동일 객체를 참조에서 제외합니다. 테스트 배치에는 훈련 UID를 넘기지 않습니다.
    with autocast(args.device):
        out = model(
            b["fmri"], b["frame_idx"], b["subj"], bank_idx=b["obj"] if model.training else None
        )
    losses = common.loss_terms(out, b, args)
    total = (
        args.lam_tok * (losses["tok_mse"] + losses["tok_cos"])
        + args.lam_proto * losses["proto"]
        + args.lam_subj * losses.get("subj", 0.0)  # ROI 모드는 피험자 분류를 사용하지 않음
        + args.lam_app * losses["app"]
    )
    return total, losses


def report(stream, log, step, max_step, split, values, lr, recent_losses):
    row = common.write_metrics(stream, step, split, values, lr)
    average = ""
    if split == "train":
        mean = torch.stack(tuple(recent_losses)).float().mean().item()
        average = f" | mean_loss(n={len(recent_losses)}) {mean:.5f}"
    log(
        f"[TRAIN] {split} step {step}/{max_step} ({step / max_step:.1%}) "
        f"| loss {row['total']:.5f}{average} | tok_mse {row['tok_mse']:.5f} "
        f"| tok_cos {row['tok_cos']:.5f} | proto {row['proto']:.5f} "
        f"| app {row['app']:.5f} | proto_acc {row['proto_acc']:.1%} | lr {row['lr']:.3e}"
    )


def finalize(model, dataset, args, step, snapshot, log):
    """Keep the resumable EMA checkpoint intact and publish a separate inference model."""
    common.initialize_bank(model, dataset, args, log=log, final=True)
    snapshot(step, "model_final.pt", rebuilt=True)
    log(f"[READY] 추론 준비 완료 | step {step} | {args.out_dir / 'model_final.pt'}")


def rebuild_existing(args, log):
    """Refresh a finished S-3 run without training targets, an optimizer or OpenCLIP."""
    source = args.rebuild_bank
    destination = args.out_dir / "model_final.pt"
    if destination.exists() or (args.out_dir / "model_latest.pt").exists():
        raise FileExistsError(f"Choose a fresh --out_dir for the rebuilt Bank: {args.out_dir}")
    log(f"[CKPT] 기존 S-3 복원 | 추가 학습 없음 | {source}")
    ck = torch.load(source, map_location="cpu", weights_only=True)
    if ck.get("args", {}).get("stage") != "s3" or "step" not in ck:
        raise ValueError("Use an S-3 checkpoint for --rebuild-bank")
    keys = read_keys(args.data_root, "train")
    if ck.get("references") != keys or list(ck.get("classes", [])) != SYN:
        raise ValueError("Training UID order or classes differ from the source checkpoint.")
    subjects = ck["subs"]
    if list(subjects) != args.subs.split(","):
        raise ValueError("Use the original subject order with --subs " + ",".join(subjects))
    # Missing subject/UID pairs stay missing. Loading uses only the saved support.
    valid = ck["model"]["bank_ok"]
    if (
        valid.shape != (len(subjects), len(keys))
        or not valid.any(0).all()
        or not valid.any(1).all()
    ):
        raise ValueError("Incomplete reference coverage in the S-3 checkpoint")
    dataset = SimpleNamespace(
        root=args.data_root,
        split="train",
        subjects=subjects,
        keys=keys,
        items=valid.nonzero(as_tuple=False).tolist(),
    )
    ck.pop("opt", None)
    ck.pop("sched", None)
    model = build_from_ckpt(ck, args).to(args.device)
    common.initialize_bank(model, dataset, args, log=log, final=True)
    ck["model"] = model.trainable_state_dict()
    common.mark_rebuilt(ck)
    common._save_checkpoint(ck, destination)
    log(f"[READY] 추론 준비 완료 | step {ck['step']} | {destination}")


def train(args, log):
    if args.stage != "s3":
        raise ValueError(f"Expected s3, got {args.stage}")
    if getattr(args, "rebuild_bank", None) is not None:
        return rebuild_existing(args, log)
    data = common.prepare_data(args, log)
    log(f"[MODEL] {args.stage.upper()} 모델 구성 및 {args.device} 이동 중")
    model = build_model(data, args)
    log(f"[MODEL] {type(model).__name__} 구성 완료 | Bank shape={tuple(model.bank_h.shape)}")

    log(
        f"[CKPT] S-3 | {args.save_every} step마다 model_step<N>.pt 보관 | "
        f"추가 저장 {sorted(data.save_steps)} | 재개용 model_latest.pt 갱신"
    )
    if args.resume:
        ck = common.read_checkpoint(model, data, args, log)
    else:
        log("[CLIP] OpenCLIP 로딩 및 범주 프로토타입 생성 중")
        model.prototypes.copy_(common.build_prototypes(args.device, log=log))
        log("[CLIP] 프로토타입 생성 완료")

    log("[OPT] AdamW 및 학습률 스케줄러 준비 중")
    opt, sched = common.optimizer(model, args)
    log("[OPT] 준비 완료")
    if args.resume:
        step = common.restore_optimizer(ck, opt, sched, log)
        # 번호별 저장을 지원하지 않았던 구버전의 마지막 체크포인트도 보존합니다.
        if getattr(args, "resume_from", None) is None and step < args.max_step:
            previous = args.out_dir / f"model_step{step}.pt"
            if not previous.exists():
                common._link_checkpoint(args.out_dir / "model_latest.pt", previous)
                log(f"[CKPT] 기존 model_latest.pt 보관 완료 | {previous.name}")
        del ck
    else:
        step = 0
        # 매칭 전에 참조 특징을 채웁니다. 이후의 EMA 갱신은 S3Model.forward에서 수행합니다.
        common.initialize_bank(model, data.dataset, args, log=log)

    model.train()
    snapshot = common.checkpoint_writer(args, data, model, opt, sched, log)
    first_step = step + 1
    test_loader = data.test_loader
    recent_losses = deque(maxlen=20)
    with common.metrics_file(args, step, log) as stream:
        while step < args.max_step:
            for batch in data.train_loader:
                if step + 1 == first_step:
                    log(f"[TRAIN] step {first_step} | 첫 배치 로딩 완료 | 순전파 및 역전파 시작")
                total, losses = batch_losses(model, batch, args)
                opt.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for group in opt.param_groups for p in group["params"]], 1.0
                )
                lr = opt.param_groups[0]["lr"]
                opt.step()
                sched.step()
                step += 1

                recent_losses.append(total.detach())
                if step == first_step or step % args.print_every == 0 or step == args.max_step:
                    values = {"total": total.detach(), **{k: v.detach() for k, v in losses.items()}}
                    report(stream, log, step, args.max_step, "train", values, lr, recent_losses)

                # 검증 전에 재개 가능한 번호별 체크포인트를 보존합니다.
                numbered = step % args.save_every == 0 or step in data.save_steps
                if numbered:
                    snapshot(step, f"model_step{step}.pt", resume_state=True, update_latest=True)
                elif step == args.max_step:
                    snapshot(step, "model_latest.pt", resume_state=True)
                if test_loader is not None and (
                    step % args.val_every == 0 or step == args.max_step
                ):
                    log(f"[EVAL] step {step} | 검증 시작 | {len(test_loader)}배치")
                    values = common.validate(model, test_loader, args, batch_losses)
                    report(stream, log, step, args.max_step, "test", values, lr, recent_losses)
                if step >= args.max_step:
                    break

    # 재개용 EMA 체크포인트가 저장된 뒤에만 Bank를 교체합니다.
    finalize(model, data.dataset, args, step, snapshot, log)
    log(f"TRAIN_DONE step {step}")


if __name__ == "__main__":
    from prism import main

    main(["s3", *sys.argv[1:]])
