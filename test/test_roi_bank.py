"""Check the fixed Bank and its derivatives against explicit Pearson matrices."""

import unittest

import torch

from train.roi_bank import FixedROIBank


def explicit_profile(q, bank, ok, subjects, excluded):
    """Reference implementation physically removes the excluded columns."""
    result = q.new_zeros(q.size(0), q.size(1), bank.size(1))
    for b, s in enumerate(subjects):
        keep = ok.all(0) & (torch.arange(bank.size(1)) != excluded[b])
        for r in range(q.size(1)):
            refs = bank[:, keep, r]
            logits = torch.corrcoef(torch.cat((q[b, r][None], refs[s])))[0, 1:]
            matrices = torch.stack([torch.corrcoef(x) for x in refs])
            sim = matrices[s]
            if len(matrices) > 1:
                sim = sim - matrices[torch.arange(len(matrices)) != s].mean(0)
            result[b, r, keep] = logits.softmax(dim=-1) @ sim
    return result


class FixedROIBankTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        self.q = torch.randn(4, 6, 8, requires_grad=True)
        self.bank = torch.randn(3, 7, 6, 8, requires_grad=True)
        self.ok = torch.ones(3, 7, dtype=torch.bool)
        self.ok[1, 2] = False
        self.s = torch.tensor([2, 0, 1, 0])
        self.idx = torch.tensor([1, 4, 6, -1])

    def test_both_paths_match_explicit_profiles_and_gradients(self):
        expected = explicit_profile(self.q, self.bank.detach(), self.ok, self.s, self.idx)
        direction = torch.randn_like(expected)
        expected_grad = torch.autograd.grad(expected, self.q, direction)[0]
        self.assertGreater(expected_grad.abs().sum(), 0)
        for limit in (0, 1 << 20):
            with self.subTest(max_gram_bytes=limit):
                layer = FixedROIBank(self.bank, self.ok, max_gram_bytes=limit)
                self.assertEqual(layer.contrast is None, limit == 0)
                self.assertFalse(layer.state_dict())
                self.assertFalse(list(layer.parameters()))
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    result = layer(self.q, self.s, self.idx)
                self.assertEqual(result.dtype, torch.float32)
                torch.testing.assert_close(result, expected, atol=2e-6, rtol=1e-4)
                grad, frozen = torch.autograd.grad(
                    result, (self.q, self.bank), direction, allow_unused=True
                )
                torch.testing.assert_close(grad, expected_grad, atol=2e-6, rtol=1e-4)
                self.assertIsNone(frozen)

    def test_excluded_rows_cannot_influence_output(self):
        original = FixedROIBank(self.bank, self.ok)
        args = self.q[:1], self.s[:1], self.idx[:1]
        expected = original(*args)
        changed = self.bank.detach().clone()
        changed[:, 1] *= -100  # Excluded in every peer, on both axes.
        changed[:, 2] = torch.nan  # Missing from one subject.
        actual = FixedROIBank(changed, self.ok)(*args)
        self.assertEqual(actual[..., [1, 2]].count_nonzero(), 0)
        torch.testing.assert_close(actual, expected)
        # The fixed Bank must not be aliased by the caller's mutable tensors.
        with torch.no_grad():
            self.bank.zero_()
            self.ok.fill_(False)
        torch.testing.assert_close(original(*args), expected)

    def test_one_subject_and_unseen_objects(self):
        subjects = torch.zeros_like(self.s)
        unseen = torch.full_like(self.idx, -1)
        bank = FixedROIBank(self.bank[:1], self.ok[:1])
        p = bank(self.q, subjects)
        torch.testing.assert_close(p, bank(self.q, subjects, unseen))
        expected = explicit_profile(self.q, self.bank[:1], self.ok[:1], subjects, unseen)
        torch.testing.assert_close(p, expected, atol=2e-6, rtol=1e-4)

    def test_safety_checks(self):
        bank = FixedROIBank(self.bank, self.ok)
        for bad_ids, bad_refs in (
            (self.s.float(), self.idx),
            (self.s[1:], self.idx),
            (self.s - 1, self.idx),
            (self.s + 1, self.idx),
            (self.s, self.idx + 1),
            (self.s, self.idx - 1),
            (self.s, self.idx.float()),
        ):
            with self.assertRaises(ValueError):
                bank(self.q, bad_ids, bad_refs)
        with self.assertRaises(ValueError):
            bank(self.q[:, :-1], self.s)
        with self.assertRaises(ValueError):
            FixedROIBank(self.bank, self.ok.int())
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            FixedROIBank(self.bank * torch.nan, self.ok)
        self.ok[0, 3:] = False
        with self.assertRaisesRegex(ValueError, "shared training"):
            FixedROIBank(self.bank, self.ok)


if __name__ == "__main__":
    unittest.main()
