"""Small CPU tests for the ROI reference bank. No dataset or checkpoints."""

import unittest

import torch

from train.roi_bank import roi_match, update_roi_bank


class ROIBankTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.q = torch.randn(4, 6, 8, requires_grad=True)
        self.bank = torch.randn(3, 7, 6, 8)
        self.ok = torch.ones(3, 7, dtype=torch.bool)
        self.ok[1, 2] = False
        self.s = torch.tensor([2, 0, 1, 0])
        self.idx = torch.tensor([1, 4, 6, -1])

    def test_explicit_pearson_matrices_and_exclusion(self):
        p, stats = roi_match(self.q, self.bank, self.ok, self.s, self.idx)
        self.assertEqual(p.shape, (4, 6, 7))
        w = stats["roi_weights"]
        torch.testing.assert_close(w.sum(-1), torch.ones(4, 6))
        self.assertEqual(stats["bank_w_ent_b"].shape, (4,))
        self.assertEqual(stats["bank_w_max_b"].shape, (4,))
        for b, s in enumerate(self.s):
            keep = self.ok.all(0) & (torch.arange(7) != self.idx[b])
            self.assertEqual(w[b, :, ~keep].count_nonzero().item(), 0)
            self.assertEqual(p[b, :, ~keep].count_nonzero().item(), 0)
            for r in range(6):
                rows = self.bank[:, keep, r]
                logits = torch.corrcoef(torch.cat([self.q[b, r][None], rows[s]]))[0, 1:]
                weights = logits.softmax(0)
                sims = torch.stack([torch.corrcoef(x) for x in rows])
                delta = sims[s] - sims[torch.arange(3) != s].mean(0)
                torch.testing.assert_close(w[b, r, keep], weights)
                torch.testing.assert_close(p[b, r, keep], weights @ delta)

    def test_invalid_and_own_columns_cannot_influence_output(self):
        p, _ = roi_match(self.q[:1], self.bank, self.ok, self.s[:1], self.idx[:1])
        self.bank[:, 1] *= -100
        self.bank[:, 2] = torch.nan
        changed, _ = roi_match(self.q[:1], self.bank, self.ok, self.s[:1], self.idx[:1])
        torch.testing.assert_close(p, changed)

    def test_backward_survives_ema_and_has_no_bank_gradient(self):
        self.bank.requires_grad_()
        before = self.bank.detach().clone()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            p, _ = roi_match(self.q, self.bank, self.ok, self.s, self.idx)
        self.assertEqual(p.dtype, torch.float32)
        torch.testing.assert_close(self.bank, before)
        update_roi_bank(self.bank, self.ok, self.q, self.s, self.idx, 0.8)
        p.square().sum().backward()
        self.assertIsNone(self.bank.grad)
        self.assertTrue(self.q.grad.isfinite().all())
        self.assertGreater(self.q.grad.abs().sum().item(), 0)
        for i in range(3):
            key = self.s[i], self.idx[i]
            before[key] = 0.8 * before[key] + 0.2 * self.q[i].detach()
        torch.testing.assert_close(self.bank, before)

    def test_single_subject_and_unknown_ids(self):
        p, stats = roi_match(self.q, self.bank[:1], self.ok[:1], self.s * 0)
        q, _ = roi_match(self.q, self.bank[:1], self.ok[:1], self.s * 0, self.idx * 0 - 1)
        torch.testing.assert_close(p, q)
        expected = stats["roi_weights"][0, 3] @ torch.corrcoef(self.bank[0, :, 3])
        torch.testing.assert_close(p[0, 3], expected)
        before = self.bank.clone()
        update_roi_bank(self.bank, self.ok, self.q, self.s, None, 0.9)
        update_roi_bank(self.bank, self.ok, self.q, self.s, self.idx * 0 - 1, 0.9)
        torch.testing.assert_close(self.bank, before)

    def test_new_and_repeated_observations(self):
        idx = torch.tensor([2, 1, 2, 1])
        subj = torch.tensor([1, 0, 1, 0])
        prev = self.bank[0, 1].clone()
        update_roi_bank(self.bank, self.ok, self.q, subj, idx, 0.75)
        torch.testing.assert_close(self.bank[1, 2], self.q[[0, 2]].mean(0))
        torch.testing.assert_close(self.bank[0, 1], 0.75 * prev + 0.25 * self.q[[1, 3]].mean(0))
        self.assertTrue(self.ok.all())

    def test_safety_checks_and_constant_features(self):
        p, _ = roi_match(self.q * 0, self.bank * 0, self.ok, self.s, self.idx)
        torch.testing.assert_close(p, torch.zeros_like(p))
        with self.assertRaisesRegex(ValueError, "reference index"):
            roi_match(self.q, self.bank, self.ok, self.s, self.idx + 1)
        self.ok[0, 1:] = False
        with self.assertRaisesRegex(ValueError, "two shared"):
            roi_match(self.q, self.bank, self.ok, self.s, self.idx)


if __name__ == "__main__":
    unittest.main()
