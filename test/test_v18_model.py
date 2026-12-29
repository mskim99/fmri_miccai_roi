"""CPU invariants for the V18 semantic gate and the two reference readers."""

import math
import unittest

import torch
from torch.nn import functional as F

from roi18.model import Bank, V18, geometry_loss, losses


class TestV18Model(unittest.TestCase):
    def setUp(self):
        seed_scope = torch.random.fork_rng(devices=[])
        seed_scope.__enter__()
        self.addCleanup(seed_scope.__exit__, None, None, None)
        torch.manual_seed(1807)
        self.full = torch.randn(6, 257, 12)
        self.local = torch.randn(6, 6, 3, 8, 12)
        self.target = torch.randn(6, 11, 12)
        # Different triplets for the two subjects. Reverse subject order to catch
        # accidental reordering during grouped retrieval.
        self.sid = torch.tensor([1, 1, 1, 0, 0, 0])
        self.rows = torch.tensor([0, 1, 2, 6, 7, 8])
        classes = torch.arange(12) // 6
        self.labels = classes[self.rows]
        self.eligible = torch.ones(12, dtype=torch.bool)
        self.eligible[self.rows] = False
        self.dist = torch.rand(6, 12).masked_fill(
            self.labels[:, None] != classes, torch.inf
        )
        self.keys = F.normalize(torch.randn(2, 12, 6, 8, 8), dim=-1)
        self.one_hot = F.one_hot(classes, 2).float()
        self.values = torch.randn(12, 16, 128)

    def pair(self, variant):
        net = V18(variant, subjects=2, width=8, dim=12, tokens=11, classes=2)
        bank = Bank(self.keys, self.one_hot, self.values if variant == "ab" else None)
        return net, bank

    def forward(self, net, bank):
        return net(self.full, self.local, self.sid, bank, self.eligible)

    @torch.no_grad()
    def test_excludes_entire_microbatch_for_both_subjects(self):
        for variant in ("a", "ab"):
            with self.subTest(variant=variant):
                net, bank = self.pair(variant)
                out = self.forward(net, bank)
                p = out["profile"]
                self.assertEqual(p.shape, (6, 6, 8, 12))
                self.assertEqual(out["query"].shape, (6, 6, 8, 8))
                self.assertEqual(out["pred"].shape, self.target.shape)
                self.assertEqual(out["logits"].shape, (6, 2))
                self.assertEqual(out["scores"].shape, (6, 12))
                self.assertEqual(p[..., self.rows].count_nonzero().item(), 0)
                scores = torch.einsum(
                    "brtd,bnrtd->brtn",
                    out["query"],
                    self.keys[self.sid][:, self.eligible],
                )
                torch.testing.assert_close(
                    p[..., self.eligible], (scores * math.sqrt(8)).softmax(-1)
                )
                changed = Bank(self.keys.clone(), self.one_hot, None)
                changed.keys[:, self.rows] *= -10
                if bank.values is not None:
                    changed.values = self.values.clone()
                    changed.values[self.rows] += 100
                other = self.forward(net, changed)
                for key in ("profile", "retrieved", "pred"):
                    torch.testing.assert_close(other[key], out[key])
                # Raw scores retain all references. KL must mask the same rows.
                torch.testing.assert_close(
                    geometry_loss(other["scores"], self.dist, self.eligible),
                    geometry_loss(out["scores"], self.dist, self.eligible),
                )

    @torch.no_grad()
    def test_ab_exact_eligible_class_residual(self):
        net, bank = self.pair("ab")
        q = net.geometry(self.local, self.sid)
        p, actual, _ = net.read(q, self.sid, bank, self.eligible)
        expected = torch.zeros_like(actual)
        offsets = torch.randn(2, 16, 128)
        for category in range(2):
            take = self.eligible & self.one_hot[:, category].bool()
            v = self.values[take]
            centered = v - v.mean(0, keepdim=True)
            mixed = net.spatial_mix.softmax(1) @ centered
            expected += torch.einsum("brtn,ntd->brtd", p[..., take], mixed)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
        shifted = self.values + offsets[self.one_hot.argmax(-1)]
        _, value, _ = net.read(
            q, self.sid, Bank(self.keys, self.one_hot, shifted), self.eligible
        )
        torch.testing.assert_close(value, actual, atol=2e-6, rtol=1e-5)

    @torch.no_grad()
    def test_zero_roi_is_exact_training_mean_under_opposite_categories(self):
        for variant in ("a", "ab"):
            with self.subTest(variant=variant):
                net, bank = self.pair(variant)
                net.geometry.mean.normal_()
                net.mean_dino.normal_()
                net.condition.normal_()
                for category in (0, 1):
                    for head in net.semantic.heads:
                        head[-1].weight.zero_()
                        head[-1].bias.zero_()
                        head[-1].bias[category] = 1
                    out = net(
                        self.full,
                        torch.zeros_like(self.local),
                        self.sid,
                        bank,
                        self.eligible,
                    )
                    self.assertTrue((out["logits"].argmax(1) == category).all())
                    for key in ("query", "profile", "direct", "retrieved", "fused"):
                        self.assertEqual(out[key].count_nonzero().item(), 0)
                    torch.testing.assert_close(
                        out["pred"],
                        net.mean_dino.expand_as(self.target),
                        rtol=0,
                        atol=0,
                    )

    def assert_gradient(self, param):
        self.assertIsNotNone(param.grad)
        self.assertTrue(param.grad.isfinite().all())
        self.assertGreater(param.grad.abs().sum().item(), 0)

    def test_losses_reach_only_their_intended_branches(self):
        for variant in ("a", "ab"):
            with self.subTest(variant=variant):
                net, bank = self.pair(variant)
                out = self.forward(net, bank)
                loss = losses(out, self.target, self.labels, self.dist, self.eligible)
                self.assertEqual(
                    set(loss), {"glob", "res", "instance", "geometry", "semantic"}
                )
                for x in loss.values():
                    self.assertTrue(x.ndim == 0 and x.isfinite())
                sum(loss[k] for k in ("glob", "res", "instance")).backward(
                    retain_graph=True
                )
                self.assertTrue(all(p.grad is None for p in net.semantic.parameters()))
                for tap in net.geometry.taps:
                    self.assert_gradient(tap[1].weight)
                for layer in (net.geometry.mix, net.direct, net.readout, net.output):
                    self.assert_gradient(layer.weight)
                self.assert_gradient(net.condition)
                if variant == "ab":
                    self.assert_gradient(net.spatial_mix)
                net.zero_grad(set_to_none=True)
                loss["geometry"].backward()
                self.assert_gradient(net.geometry.mix.weight)
                self.assertTrue(all(p.grad is None for p in net.semantic.parameters()))
                net.zero_grad(set_to_none=True)
                loss["semantic"].backward()
                for head in net.semantic.heads:
                    self.assert_gradient(head[-1].weight)
                self.assertTrue(all(p.grad is None for p in net.geometry.parameters()))

    def test_rejects_wrong_bank_variant_and_invalid_anchor_sets(self):
        with self.assertRaises(ValueError):
            self.pair("b")
        for variant in ("a", "ab"):
            net, bank = self.pair(variant)
            q = net.geometry(self.local, self.sid)
            wrong = Bank(
                self.keys, self.one_hot, self.values if variant == "a" else None
            )
            with self.assertRaisesRegex(ValueError, "bank"):
                net.read(q, self.sid, wrong, self.eligible)
            for bad in (
                self.eligible[None],
                self.eligible[:-1],
                torch.zeros_like(self.eligible),
            ):
                with self.assertRaisesRegex(ValueError, "eligibility"):
                    net.read(q, self.sid, bank, bad)
        insufficient = self.eligible.clone()
        insufficient[3:5] = False
        with self.assertRaisesRegex(ValueError, "at least two|At least two"):
            geometry_loss(torch.randn_like(self.dist), self.dist, insufficient)
