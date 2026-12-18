"""v5 import compatibility and stage-aware ROI checkpoint loading."""

from train.model_a19 import A19Model
from train.model_s3 import S3Model
from train.roi_masks import ROI_NAMES

# External callers that used ROIPrism(...) originally constructed the S-3 graph.
ROIPrism = S3Model


def from_checkpoint(ck, encoders):
    """Restore fitted masks and reference buffers. Never fit on the prediction split."""
    from train.model import check_load

    state = ck["model"]
    if tuple(ck.get("roi_names", ())) != ROI_NAMES:
        raise ValueError("Missing or incompatible ROI order in checkpoint")
    refs = ck.get("references", [])
    if len(refs) != state["bank_h"].size(1) or len(set(refs)) != len(refs):
        raise ValueError("Missing or inconsistent training reference UIDs in ROI checkpoint")
    stage = ck["args"].get("stage")
    model_class = A19Model if stage == "a19" else S3Model
    model = model_class(
        encoders,
        len(ck["classes"]),
        len(ck["subs"]),
        len(refs),
        state["roi_masks"],
        bank_c=state["bank_h"].size(-1),
        bank_lam=ck["args"].get("bank_lam", 0.9),
        bri_head="bri.weight" in state,
        n_query=state["query"].size(1),
        decoder_dim=state["query"].size(2),
    )
    check_load(model, state)
    model.reference_index = {key.split("/")[-1]: i for i, key in enumerate(refs)}
    if len(model.reference_index) != len(refs):
        raise ValueError("Duplicate ROI reference UID")
    return model
