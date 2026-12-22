"""End-to-end perceptual model checks on synthetic G33 responses."""

import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from train.v4_decoder import GLOBAL, ROITokenDecoder, branch_losses

ATTENTION_KEYS = ("sem_attn", "app_attn", "global_attn", "patch_attn")


class PerceptualTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.bank = torch.randn(3, 9, 6, 16, requires_grad=True)
        self.ok = torch.ones(3, 9, dtype=torch.bool)
        self.kwargs = dict(width=12, adapter_dim=4, clip_dim=10, n_subjects=3)
        self.model = ROITokenDecoder(self.bank, self.ok, **self.kwargs)
        self.idx = torch.tensor([1, 7])
        self.subjects = torch.tensor([0, 2])
        raw = self.bank.detach()[self.subjects, self.idx]
        self.queries = F.normalize(raw - raw.mean(-1, keepdim=True), dim=-1).requires_grad_()

    def run_model(self, **kwargs):
        return self.model(self.queries, self.subjects, self.idx, **kwargs)

    def make_c2(self):
        return ROITokenDecoder(self.bank, self.ok, **dict(self.kwargs, clip_dim=None))

    def test_c2_omits_clip_modules_and_trains_both_readouts(self):
        with patch("train.v4_decoder._CLIPReadout") as head:
            self.model = self.make_c2()
            head.assert_not_called()
        for key in self.model.state_dict():
            self.assertFalse(key.startswith(("semantic_branch.", "appearance_branch.")), key)
            self.assertNotIn(".condition.", key)
        z = self.run_model()
        expected = {
            "profiles": (2, 6, 9),
            "tokens": (2, 1374, 1024),
            "global_attn": (2, 6, 6),
            "patch_attn": (2, 1369, 6),
        }
        self.assertEqual({k: tuple(v.shape) for k, v in z.items()}, expected)
        self.assertEqual(z["profiles"][torch.arange(2), :, self.idx].count_nonzero(), 0)
        scores = branch_losses(z["tokens"], torch.randn_like(z["tokens"]))
        for score in scores:
            grad = torch.autograd.grad(score.mean(), self.model.adapter.up, retain_graph=True)[0]
            self.assertGreater(grad.abs().sum(), 0)
        sum(scores).mean().backward()
        self.assert_all_parameters_trained()

    def test_token_loss_reaches_both_branches_and_pre_match_adapters(self):
        z = self.run_model()
        expected = {
            "profiles": (2, 6, 9),
            "tokens": (2, 1374, 1024),
            "semantic": (2, 10),
            "appearance": (2, 10),
            "sem_attn": (2, 6),
            "app_attn": (2, 6),
            "global_attn": (2, 6, 6),
            "patch_attn": (2, 1369, 6),
        }
        self.assertEqual({k: tuple(v.shape) for k, v in z.items()}, expected)
        self.assertEqual(z["profiles"][torch.arange(2), :, self.idx].count_nonzero(), 0)
        for key in ("semantic", "appearance"):
            torch.testing.assert_close(z[key].norm(dim=-1), torch.ones(2))
        for key in ATTENTION_KEYS:
            torch.testing.assert_close(z[key].sum(-1), torch.ones_like(z[key][..., 0]))
        self.assertFalse(torch.allclose(z["sem_attn"], z["app_attn"]))
        F.mse_loss(z["tokens"], torch.randn_like(z["tokens"])).backward()
        self.assert_all_parameters_trained()

    def assert_all_parameters_trained(self):
        self.assertIsNone(self.bank.grad)
        self.assertGreater(self.queries.grad.abs().sum(), 0)
        for name, parameter in self.model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(parameter.grad.isfinite().all(), name)
            self.assertGreater(parameter.grad.abs().sum(), 0, name)
        self.assertEqual(self.model.subject_film.grad[1].count_nonzero(), 0)
        for weights in (self.model.adapter.down, self.model.adapter.up):
            self.assertTrue((weights.grad.flatten(1).norm(dim=-1) > 0).all())

    def test_clip_losses_and_profiles_train_the_query_adapter(self):
        z = self.run_model()
        for key in ("semantic", "appearance", "profiles"):
            loss = (z[key] * torch.randn_like(z[key])).sum()
            grad = torch.autograd.grad(loss, self.model.adapter.up, retain_graph=True)[0]
            self.assertGreater(grad.abs().sum(), 0, key)

    def test_roi_ablation_removes_all_signal_and_renormalizes_attention(self):
        self.assert_roi_ablation(ATTENTION_KEYS)

    def test_c2_roi_ablation(self):
        self.model = self.make_c2()
        self.assert_roi_ablation(("global_attn", "patch_attn"))

    def assert_roi_ablation(self, attention_keys):
        i = 3
        z = self.run_model(drop_roi=i)
        self.assertEqual(z["profiles"][:, i].count_nonzero(), 0)
        for key in attention_keys:
            self.assertEqual(z[key][..., i].count_nonzero(), 0)
            torch.testing.assert_close(z[key].sum(-1), torch.ones_like(z[key][..., 0]))
        z["tokens"].square().mean().backward()
        self.assertEqual(self.queries.grad[:, i].count_nonzero(), 0)
        self.assertEqual(self.model.subject_film.grad[:, i].count_nonzero(), 0)
        with torch.no_grad():
            self.queries[:, i].normal_(mean=0, std=50)
            altered = self.run_model(drop_roi=i)
            for key in z:
                torch.testing.assert_close(altered[key], z[key])

    @torch.no_grad()
    def test_spatial_detail_depends_on_both_clip_predictions(self):
        z = self.run_model()
        for branch, name, key in (
            (self.model.semantic_branch, "semantic", "sem_attn"),
            (self.model.appearance_branch, "appearance", "app_attn"),
        ):
            with patch.object(branch, "forward", return_value=(-z[name], z[key])):
                changed = self.run_model()
            difference = changed["tokens"] - z["tokens"]
            self.assertGreater(difference[:, :GLOBAL].abs().mean(), 1e-5)
            # A global offset would have zero standard deviation across patches.
            self.assertGreater(difference[:, GLOBAL:].std(dim=1).mean(), 1e-5)
            for key in ("global_attn", "patch_attn"):
                torch.testing.assert_close(changed[key], z[key])

    def test_each_readout_uses_roi_memory_without_clip(self):
        with torch.no_grad():
            self.model.global_readout.condition.weight.zero_()
            self.model.patch_readout.condition.weight.zero_()
        z = self.run_model()
        target = torch.randn_like(z["tokens"])
        scores = branch_losses(z["tokens"], target)
        for key, score in zip(("global_attn", "patch_attn"), scores):
            self.assertGreater(z[key].std(dim=1).mean(), 1e-5)
            grad = torch.autograd.grad(score.mean(), self.model.adapter.up, retain_graph=True)[0]
            self.assertGreater(grad.abs().sum(), 0, key)

    @torch.no_grad()
    def test_last_global_query_sets_patch_mean(self):
        outputs = []
        hook = self.model.head.global_out.register_forward_hook(
            lambda module, inputs, result: outputs.append(result)
        )
        tokens = self.run_model()["tokens"]
        hook.remove()
        torch.testing.assert_close(tokens[:, :GLOBAL], outputs[0][:, :GLOBAL])
        torch.testing.assert_close(tokens[:, GLOBAL:].mean(1), outputs[0][:, GLOBAL])
        self.assertGreater(tokens[:, GLOBAL:].std(1).mean(), 1e-5)

    def test_branch_losses_use_six_vectors_and_centered_patches_per_example(self):
        target = torch.ones(2, 1374, 1024, dtype=torch.float16)
        prediction = target.clone()
        prediction[0, :GLOBAL] += 3
        prediction[0, GLOBAL:] -= 2
        prediction[1, GLOBAL] += 512
        prediction[1, GLOBAL + 1] -= 512
        global_loss, residual_loss = branch_losses(prediction, target)
        torch.testing.assert_close(global_loss, torch.tensor([(5 * 9 + 4) / 6, 0]))
        torch.testing.assert_close(residual_loss, torch.tensor([0, 2 * 512**2 / 1369]))
        with self.assertRaises(ValueError):
            branch_losses(prediction[:, 1:], target[:, 1:])
        with self.assertRaises(ValueError):
            branch_losses(prediction, target[:1])

    @torch.no_grad()
    def test_subject_modulation_is_private_and_does_not_edit_bank(self):
        original = self.run_model()
        self.model.subject_film[2].normal_()
        changed = self.run_model()
        torch.testing.assert_close(original["profiles"], changed["profiles"])
        for key in ("tokens", "semantic", "appearance", *ATTENTION_KEYS):
            torch.testing.assert_close(original[key][0], changed[key][0])
            self.assertFalse(torch.allclose(original[key][1], changed[key][1]))

    def test_autocast_and_trainable_state_round_trip(self):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            z = self.run_model()
        for v in z.values():
            self.assertEqual(v.dtype, torch.float32)
            self.assertTrue(v.isfinite().all())
        z["tokens"].square().mean().backward()
        self.assertTrue(self.model.adapter.down.grad.isfinite().all())
        state = self.model.state_dict()
        self.assertFalse(any(k.startswith("bank.") for k in state))
        restored = ROITokenDecoder(self.bank, self.ok, **self.kwargs)
        restored.load_state_dict(state, strict=True)
        with torch.no_grad():
            expected = self.run_model()
            for key, value in restored(self.queries, self.subjects, self.idx).items():
                torch.testing.assert_close(value, expected[key], atol=0, rtol=0)

    def test_v14_content_survives_zero_profile(self):
        # q and p are independent inputs to fusion. Removing the contrast should
        # still allow different responses from the same subject to decode differently.
        self.model = self.make_c2()
        self.model.bank.contrast.zero_()
        sid = torch.zeros_like(self.subjects)
        out = self.model(self.queries, sid)
        self.assertEqual(out["profiles"].count_nonzero(), 0)
        self.assertFalse(torch.allclose(*out["tokens"].unbind(0)))
        out["tokens"].square().mean().backward()
        self.assertGreater(self.queries.grad.abs().sum(), 0)

    def test_v14_profile_and_content_both_contribute(self):
        z = self.run_model()
        # In particular the decoder cannot ignore Profile via the new direct path.
        grad = torch.autograd.grad(z["tokens"].square().mean(), z["profiles"])[0]
        self.assertGreater(grad.abs().sum(), 0)
        with patch.object(self.model.bank, "forward", return_value=torch.zeros_like(z["profiles"])):
            self.assertFalse(torch.allclose(z["tokens"], self.run_model()["tokens"]))

    def test_v14_global_local_exchange_is_bidirectional(self):
        self.assertEqual(len(self.model.blocks), 2)
        width = self.model.width
        for block in self.model.blocks:
            g = torch.randn(1, GLOBAL + 1, width, requires_grad=True)
            x = torch.randn(1, 37 * 37, width, requires_grad=True)
            next_g, next_x = block(g, x)
            g_to_x = torch.autograd.grad(next_x[:, 0].square().mean(), g, retain_graph=True)[0]
            x_to_g = torch.autograd.grad(next_g[:, 0].square().mean(), x)[0]
            self.assertGreater(g_to_x.abs().sum(), 0)
            self.assertGreater(x_to_g.abs().sum(), 0)
            self.assertEqual(block.spatial[0].groups, width)
            self.assertEqual(block.spatial[0].kernel_size, (3, 3))
        self.assertEqual(self.model.head.patch_out[-1].in_features, 3 * width)

    def test_invalid_inputs(self):
        for bad in (self.queries[:, :5], self.queries.long(), self.queries[:, :, :8]):
            with self.assertRaises(ValueError):
                self.model(bad, self.subjects)
        for roi in (-1, 6, True, 0.0):
            with self.assertRaises(ValueError):
                self.run_model(drop_roi=roi)
        with self.assertRaises(ValueError):
            ROITokenDecoder(self.bank, self.ok, n_subjects=2)
        with self.assertRaises(ValueError):
            ROITokenDecoder(self.bank, self.ok, adapter_dim=0)
        for bad_dim in (0, 1, True, 2.0):
            with self.assertRaises(ValueError):
                ROITokenDecoder(self.bank, self.ok, clip_dim=bad_dim)


if __name__ == "__main__":
    unittest.main()
