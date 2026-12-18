"""Optional brightness head on the S-3 decoder with a fixed query space."""

from train.model_s3 import S3Model


class A19Model(S3Model):
    """Keep the finalized S-3 reference Bank fixed during brightness adaptation."""

    def __init__(self, *args, bri_head=True, **kwargs):
        super().__init__(*args, bri_head=bri_head, **kwargs)
        self.finetuning = True
        self.frame_emb.requires_grad_(False)
        self.temporal.requires_grad_(False)
        self.bank_lin.requires_grad_(False)
