"""Shared V4 readout tests with subject and ROI routing on CPU."""

import unittest

import torch

from train.v4_decoder import GLOBAL, N_ROIS, ROITokenDecoder, branch_losses


class SharedDecoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(51)
        self.p = torch.randn(2, N_ROIS, 7)
        self.ids = torch.tensor([2, 0])
        self.model = ROITokenDecoder(7, width=8, n_subjects=3)

    @torch.no_grad()
    def test_identity_parameter_count_and_legacy_layout(self):
        original = ROITokenDecoder(7, width=8)
        state = self.model.state_dict()
        added = set(state) - set(original.state_dict())
        self.assertEqual(added, {"semantic_branch.subject_film", "appearance_branch.subject_film"})
        self.assertEqual(sum(state[k].numel() for k in added), 3 * 4 * N_ROIS * 8)
        for key in added:
            self.assertTrue(torch.equal(state[key], torch.zeros(3, N_ROIS, 16)))
        original.load_state_dict({k: v for k, v in state.items() if k not in added}, strict=True)
        torch.testing.assert_close(self.model(self.p, self.ids), original(self.p), atol=0, rtol=0)

    @torch.no_grad()
    def test_routing_is_subject_specific_and_restorable(self):
        profiles = self.p[:1].expand(2, -1, -1)
        base = self.model(profiles, self.ids)
        self.model.semantic_branch.subject_film[2, 1, :8].fill_(1)
        self.model.appearance_branch.subject_film[0, 3, 8:].fill_(1)
        changed = self.model(profiles, self.ids)
        self.assertFalse(torch.allclose(base[0, :GLOBAL], changed[0, :GLOBAL]))
        torch.testing.assert_close(base[1, :GLOBAL], changed[1, :GLOBAL], atol=0, rtol=0)
        self.assertFalse(torch.allclose(base[1, GLOBAL:], changed[1, GLOBAL:]))
        restored = ROITokenDecoder(7, width=8, n_subjects=3)
        restored.load_state_dict(self.model.state_dict(), strict=True)
        torch.testing.assert_close(restored(profiles, self.ids.flip(0)), changed.flip(0))
        other = restored(profiles, torch.tensor([1, 1]))
        torch.testing.assert_close(other, base, atol=0, rtol=0)

    def test_only_selected_rows_and_shared_layers_receive_gradients(self):
        out = self.model(self.p, self.ids)
        sum(branch_losses(out, torch.randn_like(out))).backward()
        for branch in (self.model.semantic_branch, self.model.appearance_branch):
            self.assertGreater(branch.project.weight.grad.abs().sum().item(), 0)
            grad = branch.subject_film.grad
            self.assertEqual(torch.count_nonzero(grad[1]).item(), 0)
            for g in grad.chunk(2, dim=-1):
                self.assertTrue((g[self.ids].abs().sum(dim=-1) > 0).all())

    def test_per_sample_losses_keep_batch_order_and_gradients(self):
        prediction = self.model(self.p, self.ids)
        target = torch.randn_like(prediction)
        target[0] = 0
        semantic, appearance = branch_losses(prediction, target, per_sample=True)
        self.assertEqual(semantic.shape, (2,))
        self.assertEqual(appearance.shape, (2,))
        for i in range(2):
            expected = branch_losses(prediction[i : i + 1], target[i : i + 1])
            torch.testing.assert_close((semantic[i], appearance[i]), expected)
        torch.testing.assert_close(
            (semantic.mean(), appearance.mean()), branch_losses(prediction, target)
        )
        (semantic[0] + appearance[0]).backward()
        for branch in (self.model.semantic_branch, self.model.appearance_branch):
            grad = branch.subject_film.grad
            self.assertEqual(torch.count_nonzero(grad[0]).item(), 0)
            self.assertGreater(grad[2].abs().sum().item(), 0)

    def test_reject_invalid_subjects(self):
        for n in (-1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "n_subjects"):
                ROITokenDecoder(7, width=8, n_subjects=n)
        for ids in (
            None,
            [2, 0],
            self.ids.int(),
            self.ids[:1],
            self.ids[:, None],
            torch.tensor([-1, 0]),
            torch.tensor([3, 1]),
            self.ids.to("meta"),
        ):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "subject_ids"):
                self.model(self.p, ids)
        with self.assertRaisesRegex(ValueError, "subject_ids"):
            ROITokenDecoder(7, width=8)(self.p, self.ids)


if __name__ == "__main__":
    unittest.main()
