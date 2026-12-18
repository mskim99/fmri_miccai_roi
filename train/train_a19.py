"""A-19 미세조정. S-3의 고정 ROI Bank를 유지하며 밝기 손실을 더합니다."""

from __future__ import annotations


import torch

from train import common
from train.model import Prism, autocast
from train.model_a19 import A19Model
from preprocess import SYN


def build_model(data, args):
    """training.roi_masks가 지정되어 있으면 ROI 모델을 사용합니다."""
    kwargs = dict(
        encoder=data.encoders,
        n_classes=len(SYN),
        n_subjects=len(data.subjects),
        bank=len(data.dataset.keys),
        bank_c=args.bank_c,
        bank_lam=args.bank_lam,
        bri_head=True,
    )
    if data.masks is not None:
        return A19Model(
            **kwargs,
            roi_masks=data.masks,
            n_query=args.roi_queries,
            decoder_dim=args.roi_decoder_dim,
        ).to(args.device)

    # training.roi_masks가 비어 있으면 기존 Prism 경로를 사용합니다.
    model = Prism(**kwargs, match_in="sem", bank_temp=True).to(args.device)
    model.finetuning = True
    return model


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
        + args.lam_bri * losses["bri"]
    )
    return total, losses


def train(args, log):
    if args.stage != "a19":
        raise ValueError(f"Expected a19, got {args.stage}")
    data = common.prepare_data(args, log)
    log(f"[MODEL] {args.stage.upper()} 모델 구성 및 {args.device} 이동 중")
    model = build_model(data, args)
    log(f"[MODEL] {type(model).__name__} 구성 완료 | Bank shape={tuple(model.bank_h.shape)}")

    # 신규 실행은 이전 단계의 가중치를, 재개는 현재 단계의 전체 상태를 복원합니다.
    ck = common.read_checkpoint(model, data, args, log)

    log("[OPT] AdamW 및 학습률 스케줄러 준비 중")
    opt, sched = common.optimizer(model, args)
    log("[OPT] 준비 완료")
    if args.resume:
        step = common.restore_optimizer(ck, opt, sched, log)
    else:
        step = 0
        # ROI 모드에서는 S-3 Bank를 검사하고 그대로 사용합니다.
        common.initialize_bank(model, data.dataset, args, log=log)
    del ck

    model.train()
    snapshot = common.checkpoint_writer(args, data, model, opt, sched, log)
    first_step = step + 1
    test_loader = data.test_loader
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
                opt.step()
                sched.step()
                step += 1

                lr = sched.get_last_lr()[0]
                if step % args.print_every == 0 or step == args.max_step:
                    values = {"total": total.detach(), **{k: v.detach() for k, v in losses.items()}}
                    common.basic_report(stream, log, step, "train", values, lr)
                elif step == first_step:
                    log(
                        f"[TRAIN] train step {step} | loss {total.detach().item():.5f} | 첫 학습 배치 완료"
                    )
                if test_loader is not None and (
                    step % args.val_every == 0 or step == args.max_step
                ):
                    log(f"[EVAL] step {step} | 검증 시작 | {len(test_loader)}배치")
                    values = common.validate(model, test_loader, args, batch_losses)
                    common.basic_report(stream, log, step, "test", values, lr)
                if step in data.save_steps:
                    snapshot(step, f"model_step{step}.pt")
                if step % args.save_every == 0 or step == args.max_step:
                    snapshot(step, "model_latest.pt", resume_state=True)
                if step >= args.max_step:
                    break

    snapshot(step, "model_final.pt")
    log(f"TRAIN_DONE step {step}")
