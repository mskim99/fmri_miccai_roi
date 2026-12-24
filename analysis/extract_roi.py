"""Read-only V14 feature tracing and paired interventions on ROI fusion.

All values are float32, with the UID axis first. For swaps, rows through
roi_profiles belong to the original query. roi_content and roi_profile_projected
are the *effective* projections after substitution. Memory is after subject FiLM.
global_features contains CLS, four registers and the hidden patch-mean slot.
patch_features pools the final pre-head patch grid into row-major spatial bins.
dino_cls and dino_patch trace the predicted output. Only dino_patch subtracts
the per-object channel mean before pooling, matching the local GT descriptor.
roi_weights always contains matching probabilities, never signed coefficients.
roi_profiles captures the effective Bank output, centered for V14-5A and V14-5A+B.
roi_conditioned is the post-FiLM vector for V14-5B and V14-5A+B.
Detail interventions hold the base ROI and semantic paths fixed.
For V14-7, base_only skips the patch re-read. no_instance keeps that re-read
but removes the six additional keys. For V14-8A+B, base_only disables both
spatial fusion layers. swap_instance substitutes the six Instance tokens before
any spatial decoding. V14-8A alone has no fusion path to ablate.
V14-9 through V14-11 swap only the semantic projection input for swap_semantic, holding the
recipient's pooled patch features fixed in the geometry and Bank paths.
For V14-10 and V14-11 swap_patches changes only the pre-pooling ViT source.
For V14-11A+B no_patch is equivalent to base_only. Energy is measured at the
native patch resolution, before the visualization grid averages nearby updates.
"""

from __future__ import annotations

import hashlib
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from train.run_io import (
    GROUP_VARIANTS,
    TRACED_VARIANTS,
    V146_VARIANTS,
    V147_VARIANTS,
    DIRECT_VARIANTS,
    PATCH_VARIANTS,
)

INTERVENTIONS = (
    "full",
    "content_only",
    "profile_only",
    "swap_content",
    "swap_profile",
    "swap_detail",
    "base_only",
    "no_instance",
    "swap_instance",
    "swap_semantic",
    "swap_patches",
    "no_patch",
    "no_profile",
)


def _donor_indices(n, intervention, permutation, categories):
    if intervention not in INTERVENTIONS:
        raise ValueError(f"Unknown intervention {intervention!r}, expected one of {INTERVENTIONS}")
    if not intervention.startswith("swap_"):
        if permutation is not None:
            raise ValueError("A donor permutation is only valid for a swap")
        return None
    p, labels = np.asarray(permutation), np.asarray(categories)
    indices = np.arange(n)
    if p.shape != (n,) or p.dtype.kind not in "iu" or not np.array_equal(np.sort(p), indices):
        raise ValueError("Expected one donor index per UID, forming a permutation")
    if labels.shape != (n,) or not np.array_equal(labels, labels[p]):
        raise ValueError("Each swap donor must belong to the same category as its recipient")
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    if np.any((p == indices) & (counts[inverse] > 1)) or np.all(p == indices):
        raise ValueError("Swap requires a different UID for each non-singleton category")
    return p.astype(np.int64)


def _trace(
    model,
    text,
    query,
    subjects,
    excluded,
    grid,
    intervention,
    donor,
    details=None,
    roi_cls=None,
    semantic_donor=None,
    roi_patches=None,
):
    """Trace a normal forward pass. Remove every hook even when a module raises."""
    import torch
    from torch.nn import functional as F

    from train.v4_decoder import GLOBAL, GRID

    values = {"roi_raw": query}
    if roi_cls is not None:
        values["roi_cls"] = roi_cls
    replacements = {}
    content, profile = model.fusion.content, model.fusion.profile
    if donor is not None and intervention == "swap_instance":
        *_, matches = model._roi_memory(donor[0], subjects, donor[1], return_matches=True)
        replacements[model.instance_encoder] = model.instance_encoder(matches, None)
    elif donor is not None:
        # Running only the donor ROI path preserves both RMS scaling and reference
        # exclusion, without decoding a second set of 1374 DINO tokens.
        projection = content if intervention == "swap_content" else profile

        def save_donor(module, inputs, output):
            replacements[module] = output

        with projection.register_forward_hook(save_donor):
            model._roi_memory(donor[0], subjects, donor[1])

    def capture_projection(module, inputs, output):
        is_content = module is content
        if intervention == ("profile_only" if is_content else "content_only"):
            # Zero *after* projection. Feeding zeros into a biased layer leaves a signal.
            output = torch.zeros_like(output)
        output = replacements.get(module, output)
        values["roi_content" if is_content else "roi_profile_projected"] = output
        return output

    def capture_adapter(module, inputs, output):
        values["roi_adapted"] = output

    def capture_weights(module, inputs, output):
        values["roi_weights"] = output

    def capture_conditioned(module, inputs):
        # The conditioned fusion input is [FiLM(content, profile), profile].
        values["roi_conditioned"] = inputs[0].chunk(2, dim=-1)[0]

    def capture_memory(module, inputs):
        values["roi_memory"] = inputs[0]

    def pool(patches):
        b, _, d = patches.shape
        image = patches.transpose(1, 2).reshape(b, d, GRID, GRID)
        cells = F.adaptive_avg_pool2d(image, (grid, grid))
        return cells.flatten(2).transpose(1, 2)

    def trace_update(name, delta):
        values[name] = pool(delta)
        if intervention == "full":
            # Adaptive pooling 37 -> 4 overlaps at bin edges and can change the mean.
            # Store per-UID mean-square energy of all updates and the common component.
            x = delta.float()
            values[name + "_energy"] = torch.stack(
                (x.square().mean((1, 2)), x.mean(1).square().mean(1)), dim=1
            )

    def capture_update(module, inputs, output):
        name = "vit_patch_delta" if module is model.patch_readout_vit else "profile_patch_delta"
        # Centered V14-11 readouts return the actual FP32 update, not query + update.
        delta = output if getattr(module, "centered", False) else output - inputs[0]
        trace_update(name, delta)

    def capture_hidden(module, inputs):
        glob, patches = inputs
        values["global_features"] = glob
        values["patch_features"] = pool(patches)

    with ExitStack() as stack:
        stack.enter_context(model.adapter.register_forward_hook(capture_adapter))
        stack.enter_context(model.bank.match_softmax.register_forward_hook(capture_weights))
        stack.enter_context(content.register_forward_hook(capture_projection))
        stack.enter_context(profile.register_forward_hook(capture_projection))
        if model.fusion.profile_modulation is not None:
            stack.enter_context(model.fusion.fuse.register_forward_pre_hook(capture_conditioned))
        stack.enter_context(model.global_readout.register_forward_pre_hook(capture_memory))
        stack.enter_context(model.head.register_forward_pre_hook(capture_hidden))
        for name in ("patch_readout_vit", "profile_refinement"):
            layer = getattr(model, name, None)
            if layer is not None:
                stack.enter_context(layer.register_forward_hook(capture_update))
        if intervention == "swap_instance":
            stack.enter_context(
                model.instance_encoder.register_forward_hook(
                    lambda module, inputs, output: replacements[module]
                )
            )
        if intervention == "swap_semantic":
            # Swap the direct readout only. In 9A-2 the same ROI descriptor is also
            # used by the geometry branch, which must keep the recipient's data.
            stack.enter_context(
                model.semantic_branch.register_forward_pre_hook(
                    lambda module, inputs: (semantic_donor, *inputs[1:])
                )
            )
        patch_mode = "full"
        if intervention in ("no_instance", "no_patch", "no_profile") or (
            intervention == "base_only" and model.detail_decoder is None
        ):
            patch_mode = intervention
        extra = {} if roi_cls is None else {"roi_cls": roi_cls}
        if roi_patches is not None:
            extra["roi_patches"] = roi_patches
        out = model(query, subjects, excluded, details=details, patch_mode=patch_mode, **extra)

    values["roi_profiles"] = out["profiles"]
    values["semantic_features"] = out["semantic"]
    for name in ("roi_instance", "spatial_features", "spatial_residual"):
        if name in out:
            values[name] = out[name]
    if details is not None:
        values["roi_detail"] = details[..., :-3].flatten(2)
    if "detail_delta" in out:
        base = out["base_tokens"][:, GLOBAL:]
        values["dino_patch_base"] = pool(base - base.mean(1, keepdim=True))
        if getattr(model, "mode", None) == "v1411ab":
            trace_update("detail_delta", out["detail_delta"])
            if intervention == "full":
                change = out["tokens"].float() - out["base_tokens"].float()
                values["base_global_max_abs"] = change[:, :GLOBAL].abs().amax((1, 2))
                values["base_patch_mean_max_abs"] = change[:, GLOBAL:].mean(1).abs().amax(1)
        else:
            values["detail_delta"] = pool(out["detail_delta"])
        if intervention == "base_only":
            out["tokens"] = out["base_tokens"]
    values["logits"] = out["semantic"].float() @ text.T
    # Keep even a one-object CLS slice independent of the full token storage.
    values["dino_cls"] = out["tokens"][:, 0].clone()
    patches = out["tokens"][:, GLOBAL:]
    values["dino_patch"] = pool(patches - patches.mean(dim=1, keepdim=True))
    values["tokens"] = out["tokens"]
    batch = {}
    for name, tensor in values.items():
        array = tensor.float().cpu().numpy()
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite values in {name} during {intervention}")
        batch[name] = array
    return batch


class Extractor:
    """Load one verified checkpoint and its original G33 bank for all subjects."""

    def __init__(self, root, step, device="cpu", batch_size=4, patch_grid=4, *, mode="v146ab"):
        if mode not in TRACED_VARIANTS:
            raise ValueError(f"Internal extraction requires mode in {TRACED_VARIANTS}")

        from train.g33_bank import load_bank
        from train.v4_decoder import GRID
        from train.v4_predict import load_decoder

        from train.semantic_decoder import SemanticDecoder as Decoder

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be positive")
        if type(patch_grid) is not int or not 2 <= patch_grid <= GRID:
            raise ValueError(f"patch_grid must be in [2, {GRID}]")
        self.root, self.device = Path(root), device
        self.batch_size, self.patch_grid = batch_size, patch_grid
        self.mode = mode
        self.weights = self.root / mode / f"decoder_{step}.pt"
        ckpt = load_decoder(self.weights, mode, step)
        self.network = ckpt["network"]
        self.subjects = list(ckpt["subjects"])
        self.state, self.digest = load_bank(
            SimpleNamespace(out=self.root, subs=self.subjects, variant=self.mode)
        )
        peers = self.state["subjects"]
        if (
            self.digest != ckpt["bank"]
            or len(peers) != ckpt["network"]["n_subjects"]
            or len(set(peers)) != len(peers)
            or not self.subjects
            or not set(self.subjects) <= set(peers)
        ):
            raise ValueError(f"Incompatible G33 bank or subjects for {self.weights}")
        self.refs = list(self.state["refs"])
        self.columns = {key.split("/")[1]: i for i, key in enumerate(self.refs)}
        if len(self.columns) != len(self.refs):
            raise ValueError("Duplicate UID in G33 bank")
        layout = {"roi_masks": self.state["roi_masks"]} if mode in PATCH_VARIANTS else {}
        model = Decoder(self.state["bank_h"], self.state["bank_ok"], **layout, **ckpt["network"])
        model.load_state_dict(ckpt["model"], strict=True)
        self.model = model.eval().requires_grad_(False).to(device)
        self.text = ckpt["text"].float().to(device)
        self.classes = list(ckpt["classes"])

    def _queries(self, subject, uids, split):
        from preprocess import is_component
        from train.g33_bank import load_queries

        if split not in ("test", "train"):
            raise ValueError("split must be 'test' or 'train'")
        if subject not in self.subjects:
            raise ValueError(f"{subject} was not trained in {self.weights}")
        if not uids or len(set(uids)) != len(uids) or not all(is_component(u) for u in uids):
            raise ValueError("Expected nonempty unique UIDs without category prefixes")
        sid = self.state["subjects"].index(subject)
        columns = np.array([self.columns.get(u, -1) for u in uids], dtype=np.int64)
        seen = columns >= 0
        if split == "test" and seen.any():
            raise ValueError("Test UIDs overlap the G33 reference bank")
        bank = self.state["bank_h"]
        rows = np.empty((len(uids), *bank.shape[2:]), dtype=np.float32)
        if seen.any():
            # V4 training uses the bank row as its query and masks its own column.
            rows[seen] = bank[sid, columns[seen]].numpy()
        if not seen.all():
            unseen = [uids[i] for i in np.flatnonzero(~seen)]
            rows[~seen] = load_queries(
                self.root / subject / "g33", subject, self.state, self.digest, split, unseen
            )
        return sid, rows, columns

    def iter_features(
        self,
        subject,
        uids,
        *,
        split="test",
        intervention="full",
        permutation=None,
        categories=None,
    ):
        """Yield batches in UID order. Supply one cohort-wide donor permutation per swap.

        Pass bare UIDs. Use split='train' for reference or held-out training UIDs.
        Swaps operate within subject and category, across batch boundaries. Categories
        with just one member are passed through unchanged. Labels never enter the model.
        """
        import torch

        uids = list(uids)
        donors = _donor_indices(len(uids), intervention, permutation, categories)
        sid, rows, columns = self._queries(subject, uids, split)

        from train.v4_predict import roi_features

        extra = roi_features(
            self.mode, self.root / subject / "g33", subject, self.state, self.digest, split, uids
        )
        roi_cls = extra.get("roi_cls")
        roi_patches = extra.get("roi_patches")
        if self.mode in PATCH_VARIANTS and intervention == "full":
            # Hash the fp16 inputs in UID order. Do not export a second copy of them in NPZ.
            self.patch_digest = hashlib.sha256(roi_patches.contiguous().numpy()).hexdigest()
        if intervention in ("no_patch", "swap_patches") and self.mode not in PATCH_VARIANTS:
            raise ValueError(f"{intervention} requires V14-10 or V14-11 patch tokens")
        if intervention == "no_profile" and self.mode != "v1410ab":
            raise ValueError("no_profile requires v1410ab")
        if intervention == "swap_semantic" and self.mode not in DIRECT_VARIANTS:
            raise ValueError("swap_semantic requires a direct semantic projection")
        details = None
        if intervention == "base_only" and self.mode not in (
            *V146_VARIANTS,
            *V147_VARIANTS,
            "v148ab",
            "v1411ab",
        ):
            raise ValueError("base_only needs a V14-6, V14-7, V14-8A+B or V14-11A+B decoder")
        if intervention == "no_instance" and self.mode != "v147ab":
            raise ValueError("no_instance requires v147ab")
        if intervention == "swap_instance" and self.mode not in ("v147ab", "v148ab"):
            raise ValueError("swap_instance requires v147ab or v148ab")
        if self.mode in GROUP_VARIANTS:
            from train.g33_bank import load_details

            details = load_details(
                self.root / subject / "g33", subject, self.state, self.digest, split, uids
            )
        elif intervention == "swap_detail":
            raise ValueError("swap_detail needs intra-ROI tokens")

        def inputs(index):
            query = torch.from_numpy(rows[index]).to(self.device)
            excluded = None
            if split == "train":
                excluded = torch.from_numpy(columns[index]).to(self.device)
            return query, excluded

        for start in range(0, len(uids), self.batch_size):
            index = slice(start, start + self.batch_size)
            with torch.inference_mode():
                query, excluded = inputs(index)
                subjects = torch.full((len(query),), sid, device=self.device, dtype=torch.long)
                donor = semantic_donor = None
                detail_index = patch_index = index
                if intervention == "swap_patches":
                    # Both UIDs share the same subject layout. Keep CLS and ROI means fixed.
                    patch_index = donors[index]
                elif intervention == "swap_detail":
                    detail_index = donors[index]
                elif intervention == "swap_semantic":
                    src = torch.from_numpy(rows) if roi_cls is None else roi_cls
                    semantic_donor = src[donors[index]].to(self.device)
                elif donors is not None:
                    donor = inputs(donors[index])
                batch = _trace(
                    self.model,
                    self.text,
                    query,
                    subjects,
                    excluded,
                    self.patch_grid,
                    intervention,
                    donor,
                    None if details is None else details[detail_index].to(self.device),
                    roi_cls=None if roi_cls is None else roi_cls[index].to(self.device),
                    semantic_donor=semantic_donor,
                    roi_patches=None
                    if roi_patches is None
                    else roi_patches[patch_index].to(self.device),
                )
            # Do not leak torch.inference_mode() to generator consumers.
            yield batch
