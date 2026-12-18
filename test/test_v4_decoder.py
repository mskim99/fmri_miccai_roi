"""Independent ROI readout checks using full TRELLIS token shapes on CPU."""

import unittest

import torch

from train.v4_decoder import ROITokenDecoder, branch_losses


class ROITokenDecoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(70)
        self.model = ROITokenDecoder(n_refs=7, width=8)
        self.profiles = torch.randn(1, 6, 7)
        self.profiles[..., 3] = 0

    @torch.no_grad()
    def test_fusion_and_per_roi_scale(self):
        p = self.profiles
        norm = p / p.square().mean(-1, keepdim=True).sqrt()
        sem = self.model.semantic_branch(norm)
        app = self.model.appearance_branch(norm)
        prediction = self.model(p)
        self.assertEqual(prediction.shape, (1, 1374, 1024))
        torch.testing.assert_close(prediction[:, :5], sem[:, :5])
        torch.testing.assert_close(prediction[:, 5:].mean(1), sem[:, 5])
        torch.testing.assert_close(prediction[:, 5:], sem[:, 5:] + app)
        self.assertLess(app.mean(1).abs().max().item(), 1e-6)
        scaled = self.model(p * torch.arange(1, 7)[None, :, None])
        torch.testing.assert_close(prediction, scaled)
        changed = self.model(p.flip(1))
        self.assertFalse(torch.allclose(prediction[:, :5], changed[:, :5]))
        self.assertFalse(torch.allclose(prediction[:, 5:], changed[:, 5:]))

    def test_losses_recover_separate_components(self):
        pred = torch.full((1, 1374, 1024), 2.0)
        pred[:, :5] = 3
        pred[:, 5] += 1
        pred[:, 6] -= 1
        sem, app = branch_losses(pred, torch.zeros_like(pred))
        self.assertAlmostEqual(sem.item(), (5 * 9 + 4) / 6, places=5)
        self.assertAlmostEqual(app.item(), 2 / 1369)
        for loss in branch_losses(pred, pred.clone()):
            self.assertEqual(loss.item(), 0)

    def test_selective_gradients(self):
        pred = self.model(self.profiles)
        losses = branch_losses(pred, torch.randn_like(pred))
        branches = (self.model.semantic_branch, self.model.appearance_branch)
        for i, loss in enumerate(losses):
            self.model.zero_grad(set_to_none=True)
            loss.backward(retain_graph=i == 0)
            norms = [
                sum(param.grad.norm().item() for param in branch.parameters())
                for branch in branches
            ]
            self.assertGreater(norms[i], 1e-4)
            self.assertLess(norms[1 - i], 1e-5 * norms[i])

    @torch.no_grad()
    def test_finite_autocast_and_state_restore(self):
        empty = torch.zeros_like(self.profiles)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            pred = self.model(empty)
            self.assertTrue(torch.isfinite(pred).all())
            self.assertEqual(pred.dtype, torch.float32)
        restored = ROITokenDecoder(7, width=8)
        restored.load_state_dict(self.model.state_dict())
        torch.testing.assert_close(
            restored(self.profiles), self.model(self.profiles), rtol=0, atol=0
        )

    def test_invalid_shapes(self):
        for p in (torch.ones(1, 5, 7), torch.ones(1, 6, 8), self.profiles.long()):
            with self.assertRaises(ValueError):
                self.model(p)
        with self.assertRaises(ValueError):
            branch_losses(self.profiles, self.profiles)
        with self.assertRaises(ValueError):
            ROITokenDecoder(1)


if __name__ == "__main__":
    unittest.main()
