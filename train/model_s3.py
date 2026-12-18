"""S-3 | 동결 ViT → 학습 가능한 시간 특징 → ROI 매칭 → 두 분기 → 디코더 → Bank EMA 갱신."""

from __future__ import annotations

from torch import nn

from train.model import TemporalStem
from train.roi_bank import roi_match, update_roi_bank
from train.roi_layers import ROILayers


class S3Model(ROILayers):
    """훈련 배치마다 같은 UID를 매칭에서 제외하고 순전파 마지막에 Bank를 갱신합니다."""

    def __init__(
        self,
        encoder,
        n_classes,
        n_subjects,
        bank,
        roi_masks,
        bank_c=32,
        bank_lam=0.9,
        bri_head=False,
        n_query=1374,
        decoder_dim=768,
    ):
        super().__init__(
            encoder, n_classes, n_subjects, bank, roi_masks, bank_c, bank_lam, n_query, decoder_dim
        )
        self.finetuning = False
        d = self.encoders[0].pos_embed.shape[-1]
        # ViT는 두 단계 모두 고정됩니다. 모듈 등록 순서는 v5 옵티마이저와 호환됩니다.
        self.frame_emb = nn.Embedding(10, d)
        self.temporal = TemporalStem(d)
        self.bank_lin = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, bank_c))

        self.init_branches(bank, decoder_dim, bri_head)
        self.init_decoder(n_query, decoder_dim)

    def encode_query(self, fmri, frame_idx, subj):
        z = self.encode_frames(fmri, subj)
        if frame_idx.shape != z.shape[:2]:
            raise ValueError("Expected one frame ID per input time point")
        z = z + self.temporal(z, self.frame_emb(frame_idx))
        return self.bank_lin(z.mean(1)).float()

    def decode_profiles(self, profiles):
        p = self.normalize_profiles(profiles)
        semantic = self.semantic_branch(p)
        appearance = self.appearance_branch(p)
        return self.decode(semantic, appearance)

    def forward(
        self, fmri, frame_idx, subj=None, perceptive_override=None, bank_idx=None, bank_init=False
    ):
        subj = self.subject_ids(fmri, subj, perceptive_override)
        # 1. ROI별 특징 [B, T, R, D]을 시간축으로 통합하고 투영합니다.
        q = self.encode_query(fmri, frame_idx, subj)
        if bank_init:
            return {"bank_cur": q}
        if self.training and (bank_idx is None or (bank_idx < 0).any()):
            raise ValueError("ROI training needs training UID indices for self-exclusion")

        # 2. 갱신 전 Bank로 매칭합니다. 손실의 경사가 q까지 전달됩니다.
        profiles, stats = roi_match(q, self.bank_h, self.bank_ok, subj, bank_idx)
        out = self.decode_profiles(profiles)
        out.update(stats, roi_profile=profiles, roi_query=q)

        # 3. 학습 시에만 현재 배치의 특징을 이동평균으로 반영합니다.
        if self.training and not self.finetuning:
            update_roi_bank(self.bank_h, self.bank_ok, q, subj, bank_idx, self.bank_lam)
        return out
