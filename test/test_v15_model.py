"""CPU numerical checks for V15 projections, routing, exclusion and gradients."""

import unittest

import torch
from torch.nn import functional as F

from train.v15_model import V15Model


def make(variant="ab"):
    torch.manual_seed(17)
    masks = torch.randn(2, 7, 256).softmax(1)[:, :6]
    net = V15Model(
        variant,
        ["s0", "s1"],
        ["a", "b", "c", "d"],
        masks,
        width=24,
        queries=9,
        bank_c=4,
        roi_width=16,
        vit_lin=2,
    )
    torch.manual_seed(23)  # Generate identical synthetic references for all variants.
    net.bank_h.normal_()
    net.match_h.normal_()
    net.bank_ok.fill_(True)
    return net


class TestV15Model(unittest.TestCase):
    def test_gram_identity_and_exclusion(self):
        m = make()
        q, match = torch.randn(3, 1024), torch.randn(3, 256)
        subj, idx = torch.tensor([1, 0, 1]), torch.tensor([0, 1, -1])
        profile, roi, w, _ = m._profiles(q, match, subj, idx, phase=2)

        def unit(x):
            return F.normalize(x - x.mean(-1, keepdim=True), dim=-1)

        u = unit(m.bank_h)
        g = u @ u.transpose(-1, -2)
        for j, (s, k) in enumerate(zip(subj, idx)):
            self.assertAlmostEqual(w[j].sum().item(), 1.0, places=6)
            contrast = w[j] @ (g[s] - g[1 - s])
            mask = m.masks[s].sqrt().repeat_interleave(4, dim=-1)
            region = mask[:, None, :] * u[s]
            obs = (mask * unit(q)[j])[:, None, :] @ region.transpose(-1, -2)
            exp = w[j] @ (region @ region.transpose(-1, -2))
            residual = obs[:, 0] - exp
            if k >= 0:
                self.assertEqual(w[j, k].item(), 0.0)
                contrast[k] = 0.0
                residual[:, k] = 0.0
            else:
                self.assertTrue((w[j] > 0).all())
            torch.testing.assert_close(profile[j], contrast, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(roi[j], residual, atol=1e-6, rtol=1e-5)

        # Identical semantics, different perceptive input: only the new path changes.
        p2, r2, _, _ = m._profiles(-q, match, subj, idx, phase=2)
        torch.testing.assert_close(profile, p2)
        self.assertFalse(torch.allclose(r2, roi))

    @torch.no_grad()
    def test_ablations_start_identically(self):
        x = torch.randn(2, 6, 257, 1024)
        s, i = torch.tensor([1, 0]), torch.tensor([1, -1])
        baseline = make("base").eval()
        self.assertIsNone(baseline.roi)
        ref = baseline(x, s, i, 3)
        self.assertIsNone(ref["roi_residual"])
        del baseline
        for variant in ("a", "ab"):
            m = make(variant).eval()
            self.assertEqual(hasattr(m.roi, "attn"), variant == "ab")
            out = m(x, s, i, 3)
            for key in ("cond_tokens", "sem_clip", "app", "subj_logit"):
                torch.testing.assert_close(out[key], ref[key], rtol=0.0, atol=0.0)
            self.assertEqual(out["cond_tokens"].shape, (2, 9, 1024))
            self.assertEqual(out["app"].shape, (2, 2))
            self.assertEqual(out["roi_residual"].shape, (2, 6, 4))
            del m

    def test_joint_gradients_and_phase_gating(self):
        m = make()
        x, s, i = torch.randn(2, 6, 257, 1024), torch.tensor([0, 1]), torch.tensor([1, 2])
        out = m(x, s, i, 1)
        self.assertIsNone(out["roi_residual"])
        F.cross_entropy(out["subj_logit"], s).backward()
        self.assertGreater(m.bank_lin.weight.grad.norm().item(), 0.0)
        self.assertIsNone(m.roi.film.weight.grad)
        m.zero_grad(set_to_none=True)
        out = m(x, s, i, 2)
        out["cond_tokens"].square().mean().backward()
        self.assertGreater(m.roi.film.weight.grad.norm().item(), 0.0)
        self.assertIsNone(m.roi.out.weight.grad)
        m.zero_grad(set_to_none=True)
        # Simulate a learned A output. The rest of A starts receiving gradients.
        with torch.no_grad():
            m.roi.film.weight.normal_(std=0.01)
        out = m(x, s, i, 3)
        out["cond_tokens"].square().mean().backward()
        for w in (m.roi.out.weight, m.roi.enc[1].weight, m.bank_lin.weight, m.match[1].weight):
            self.assertGreater(w.grad.norm().item(), 0.0)
        self.assertIsNone(m.bank_h.grad)
        self.assertIsNone(m.match_h.grad)

    def test_banks_and_repeated_rows(self):
        m = make().eval()
        m.bank_ok.zero_()
        s, i = torch.tensor([1, 0]), torch.tensor([1, 1])
        x = torch.randn(2, 6, 257, 1024)
        m.set_stats(torch.zeros_like(m.feat_mu), torch.ones_like(m.feat_sd))
        m.seed_bank(x, s, i)
        self.assertEqual(m.bank_ok.sum().item(), 2)
        with self.assertRaises(ValueError):
            m.seed_bank(x, s, i)
        with self.assertRaises(RuntimeError):
            m.update_bank({}, s, i)
        m.train()
        with self.assertRaises(ValueError):
            m.update_bank({}, s, -i)
        out = {"bank_cur": torch.randn(2, 1024), "match_cur": torch.randn(2, 256)}
        before = m.bank_h.clone()
        m.update_bank(out, torch.ones_like(s), i)
        torch.testing.assert_close(
            m.bank_h[1, 1],
            before[1, 1] * 0.81 + out["bank_cur"][0] * 0.09 + out["bank_cur"][1] * 0.1,
        )
        torch.testing.assert_close(m.bank_h[0], before[0])


if __name__ == "__main__":
    unittest.main()
