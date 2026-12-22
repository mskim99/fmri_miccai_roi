"""V14-4B gradient routing, frozen CLIP base, ROI ablations and offline restoration."""

import sys
import unittest
from unittest.mock import patch

import torch

from train.clip_block import CLIPTail
from train.v4_decoder import branch_losses
from train.v144b import SemanticDecoder, SemanticModulation, validate_network


class SemanticDecoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(144)
        self.bank = torch.randn(3, 7, 6, 16)
        self.valid = torch.ones(3, 7, dtype=torch.bool)
        self.spec = dict(width=16, heads=2, out_dim=8, rank=2, causal=True)
        self.net = dict(width=12, adapter_dim=4, clip_dim=8, n_subjects=3, clip_spec=self.spec)
        self.sid = torch.tensor([2, 0])
        self.excluded = torch.tensor([1, 4])
        self.query = self.bank[self.sid, self.excluded]
        self.tail = CLIPTail(**self.spec)
        self.model = SemanticDecoder(self.bank, self.valid, tail=self.tail, **self.net)

    def test_semantic_film_broadcasts_only_across_slots(self):
        film = SemanticModulation(8, 12)
        x, s = torch.randn(2, 6, 12), torch.randn(2, 8)
        gamma, beta = film.modulation(s).chunk(2, dim=-1)
        torch.testing.assert_close(film(x, s), x * (1 + gamma[:, None]) + beta[:, None])

    def test_dino_reaches_both_text_adapters_and_trainable_geometry_on_first_step(self):
        model = self.model
        self.assertIs(model.semantic_branch.tail, self.tail)
        self.assertEqual(model.semantic_branch.queries.shape, (1, 12))
        self.assertFalse(hasattr(model, "appearance_branch"))
        self.assertFalse(hasattr(model, "patch_factor"))
        self.assertFalse(hasattr(model.patch_readout, "condition"))
        self.assertFalse(hasattr(model.global_readout, "condition"))
        trainable = {p for p in model.parameters() if p.requires_grad}
        text_lora = set(self.tail.lora_parameters())
        frozen = {p: p.detach().clone() for p in self.tail.parameters() if p not in text_lora}
        self.assertEqual(set(model.parameters()) - trainable, set(frozen))

        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        out = model(self.query, self.sid, self.excluded)
        global_loss, residual = branch_losses(out["tokens"], torch.randn_like(out["tokens"]))
        for loss in (global_loss, residual):
            grad = torch.autograd.grad(loss.mean(), out["semantic"], retain_graph=True)[0]
            self.assertTrue((grad.abs().sum(-1) > 0).all())
        (global_loss + residual).mean().backward()
        for name, p in model.named_parameters():
            self.assertEqual(p.grad is not None, p.requires_grad, name)
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), name)
        for p in (
            self.tail.q_lora[1].weight,
            self.tail.v_lora[1].weight,
            model.adapter.up,
            model.subject_film,
            model.head.patch_out[-1].weight,
            model.head.global_out[-1].weight,
            model.semantic_modulation.modulation[-1].weight,
        ):
            self.assertGreater(p.grad.abs().sum().item(), 0)
        optimizer.step()
        for p, before in frozen.items():
            torch.testing.assert_close(p, before, atol=0, rtol=0)

    @torch.no_grad()
    def test_shapes_offline_restore_and_roi_ablation(self):
        model = self.model.eval()
        out = model(self.query, self.sid, self.excluded)
        shapes = {
            "tokens": (2, 1374, 1024),
            "semantic": (2, 8),
            "sem_attn": (2, 6),
            "global_attn": (2, 6, 6),
            "patch_attn": (2, 1369, 6),
            "profiles": (2, 6, 7),
        }
        self.assertEqual({name: tuple(t.shape) for name, t in out.items()}, shapes)
        torch.testing.assert_close(out["semantic"].norm(dim=-1), torch.ones(2))
        self.assertEqual(out["profiles"][torch.arange(2), :, self.excluded].count_nonzero(), 0)
        with patch.dict(sys.modules, {"open_clip": None}):
            restored = SemanticDecoder(self.bank, self.valid, **self.net).eval()
            restored.load_state_dict(model.state_dict(), strict=True)
            torch.testing.assert_close(
                restored(self.query, self.sid, self.excluded), out, atol=0, rtol=0
            )
        dropped = 3
        a = restored(self.query, self.sid, self.excluded, drop_roi=dropped)
        for key in ("global_attn", "patch_attn", "sem_attn"):
            self.assertEqual(a[key][..., dropped].count_nonzero(), 0)
            torch.testing.assert_close(a[key].sum(-1), torch.ones_like(a[key][..., 0]))
        self.assertEqual(a["profiles"][:, dropped].count_nonzero(), 0)
        changed = self.query.clone()
        changed[:, dropped].normal_(std=100)
        b = restored(changed, self.sid, self.excluded, drop_roi=dropped)
        torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_reject_vision_tail_or_schedule_metadata(self):
        for cfg in (
            self.net | {"clip_spec": self.spec | {"causal": False}},
            self.net | {"clip_spec": {"text": self.spec, "vision": self.spec}},
            self.net | {"clip_dim": 10},
            self.net | {"clip_spec": self.spec | {"rank": 17}},
            self.net | {"branch_steps": 1000},
        ):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                validate_network(cfg)
        with self.assertRaises(ValueError):
            SemanticDecoder(
                self.bank, self.valid, tail=CLIPTail(**(self.spec | {"rank": 1})), **self.net
            )
