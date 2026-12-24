"""Small CPU-only readout tests. No project data, CLIP download or mesh required."""

import unittest
from unittest.mock import patch

import numpy as np

from analysis.extract_roi import Extractor, _donor_indices


try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None


class SwapTests(unittest.TestCase):
    def test_reject_unsupported_decoder(self):
        with self.assertRaisesRegex(ValueError, "mode"):
            Extractor("dummy", 1, mode="c2")

    def test_same_category_only_and_singletons(self):
        labels = ["A", "A", "B", "C", "C"]
        valid = [1, 0, 2, 4, 3]
        np.testing.assert_array_equal(_donor_indices(5, "swap_profile", valid, labels), valid)
        for invalid in (
            None,
            [1, 0],
            [1, 0, 2, 4, 4],
            [1, 2, 0, 4, 3],
            [0, 1, 2, 4, 3],
            np.array(valid, float),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _donor_indices(5, "swap_content", invalid, labels)
        with self.assertRaises(ValueError):
            _donor_indices(2, "swap_content", [0, 1], ["A", "B"])
        with self.assertRaises(ValueError):
            _donor_indices(5, "content_only", valid, labels)


@unittest.skipIf(torch is None, "V14 forward tests need PyTorch")
class ExtractorTests(unittest.TestCase):
    mode = "v145a"

    def setUp(self):
        from train.semantic_decoder import SemanticDecoder

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(14)
        self.net = dict(
            width=12,
            adapter_dim=4,
            clip_dim=8,
            n_subjects=3,
            clip_spec=dict(width=8, heads=2, out_dim=8, rank=2, causal=True),
        )
        self.bank = torch.randn(3, 7, 6, 16)
        ok = torch.ones(3, 7, dtype=torch.bool)
        state = dict(
            subjects=["s0", "s1", "s2"],
            refs=[f"A/u{i}" for i in range(7)],
            bank_h=self.bank,
            bank_ok=ok,
        )
        options = {"mode": self.mode}
        self.net["profile_mode"] = self.mode
        self.model = SemanticDecoder(self.bank, ok, **self.net).eval().requires_grad_(False)
        self.model.subject_film.normal_(std=0.1)
        self.text = torch.nn.functional.normalize(torch.randn(13, 8), dim=1)
        ckpt = dict(
            subjects=["s2", "s1"],
            bank="v1",
            network=self.net,
            classes=list(range(13)),
            text=self.text,
            model=self.model.state_dict(),
        )
        with (
            patch("train.g33_bank.load_bank", return_value=(state, "v1")),
            patch("train.v4_predict.load_decoder", return_value=ckpt) as loader,
        ):
            self.ex = Extractor("dummy", 123, batch_size=2, patch_grid=3, **options)
            self.assertEqual(self.ex.weights.parent.name, self.mode)
            loader.assert_called_once_with(self.ex.weights, self.mode, 123)
        self.uids = ["p", "q", "r"]
        self.queries = torch.randn(3, 6, 16)

        def cached(root, subject, state, digest, split, uids):
            return self.queries[[self.uids.index(u) for u in uids]].numpy()

        loader = patch("train.g33_bank.load_queries", side_effect=cached)
        loader.start()
        self.addCleanup(loader.stop)

    def test_parity_and_exclusion(self):
        ids = torch.tensor([2, 2])
        with torch.inference_mode():
            out = self.model(self.queries[:2], ids)
            memory, _, _ = self.model._roi_memory(self.queries[:2], ids)
        batches = self.ex.iter_features("s2", self.uids)
        actual = next(batches)
        self.assertFalse(torch.is_inference_mode_enabled())
        self.assertEqual(actual["global_features"].shape, (2, 6, 12))
        self.assertEqual(actual["patch_features"].shape, (2, 9, 12))
        self.assertNotIn("factor_features", actual)
        self.assertNotIn("appearance_features", actual)
        np.testing.assert_array_equal(actual["dino_cls"], actual["tokens"][:, 0])
        pixels = actual["tokens"][:, 5:].reshape(2, 37, 37, 1024)
        spatial_mean = pixels.mean(axis=(1, 2), dtype=np.float64)
        bins = [slice(0, 13), slice(12, 25), slice(24, 37)]
        target = np.stack(
            [
                pixels[:, i, j].mean(axis=(1, 2), dtype=np.float64) - spatial_mean
                for i in bins
                for j in bins
            ],
            axis=1,
        )
        np.testing.assert_allclose(actual["dino_patch"], target, atol=1e-5)
        self.assertEqual(next(batches)["tokens"].shape, (1, 1374, 1024))
        for key, original in (
            ("tokens", out["tokens"]),
            ("roi_profiles", out["profiles"]),
            ("semantic_features", out["semantic"]),
            ("roi_memory", memory),
            ("logits", out["semantic"] @ self.text.T),
        ):
            np.testing.assert_array_equal(actual[key], original.numpy())

        # Verify weights independently by centered dot products for the correct bank peer.
        def unit(x):
            return torch.nn.functional.normalize(x - x.mean(-1, keepdim=True), dim=-1)

        query = unit(torch.from_numpy(actual["roi_adapted"]))
        scores = torch.einsum("brd,krd->brk", query, unit(self.bank[2]))
        np.testing.assert_allclose(actual["roi_weights"], scores.softmax(-1).numpy(), atol=1e-6)
        train = next(self.ex.iter_features("s2", ["u5", "q"], split="train"))
        np.testing.assert_array_equal(train["roi_raw"][0], self.bank[2, 5].numpy())
        np.testing.assert_array_equal(train["roi_weights"][0, :, 5], 0)
        np.testing.assert_array_equal(train["roi_profiles"][0, :, 5], 0)
        self.assertTrue((train["roi_weights"][1, :, 5] > 0).all())
        with self.assertRaisesRegex(ValueError, "overlap"):
            next(self.ex.iter_features("s2", ["u4"]))
        with self.assertRaisesRegex(ValueError, "not trained"):
            next(self.ex.iter_features("s0", self.uids))

    def test_interventions_cross_batch_and_cleanup(self):
        p = [2, 0, 1]

        def run(mode):
            options = dict(permutation=p, categories=["A"] * 3) if mode.startswith("swap_") else {}
            batches = self.ex.iter_features("s2", self.uids, intervention=mode, **options)
            result = []
            for b in batches:
                c = torch.from_numpy(b["roi_content"])
                r = torch.from_numpy(b["roi_profile_projected"])
                fusion = self.model.fusion
                if self.mode in ("v145b", "v145ab"):
                    gamma, beta = fusion.profile_modulation(r).chunk(2, dim=-1)
                    c = torch.nn.functional.layer_norm(c, (c.shape[-1],)) * (1 + gamma) + beta
                    np.testing.assert_allclose(b["roi_conditioned"], c.numpy(), atol=1e-6)
                    update = fusion.fuse(torch.cat((c, r), dim=-1))
                else:
                    self.assertNotIn("roi_conditioned", b)
                    update = fusion.fuse(torch.cat((c, r, c * r), dim=-1))
                memory = fusion.norm(c + update + fusion.position)
                gain, offset = self.model.subject_film[2].chunk(2, dim=-1)
                expected = memory * (1 + gain) + offset
                np.testing.assert_allclose(b["roi_memory"], expected.numpy(), atol=1e-6)
                result.append(np.stack((b["roi_content"], r.numpy()), 1))
            return np.concatenate(result)

        base = run("full")
        for i, mode in enumerate(("swap_content", "swap_profile")):
            effect = run(mode)
            np.testing.assert_allclose(effect[:, i], base[p, i], atol=2e-6)
            np.testing.assert_array_equal(effect[:, 1 - i], base[:, 1 - i])
        for i, mode in enumerate(("profile_only", "content_only")):
            effect = run(mode)
            np.testing.assert_array_equal(effect[:, i], 0)
            np.testing.assert_array_equal(effect[:, 1 - i], base[:, 1 - i])
        with patch.object(self.ex.model.head, "forward", side_effect=RuntimeError("fail")):
            with self.assertRaisesRegex(RuntimeError, "fail"):
                run("content_only")
        np.testing.assert_array_equal(run("full"), base)


class V145BExtractorTests(ExtractorTests):
    mode = "v145b"


class V145ABExtractorTests(ExtractorTests):
    mode = "v145ab"


if __name__ == "__main__":
    unittest.main()
