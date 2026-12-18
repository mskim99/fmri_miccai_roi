"""Balanced shared V4 batches, exact coverage, and deterministic resume."""

import io
import itertools
import random
import unittest

import numpy as np
import torch

from train.v4_sampling import BalancedSampler


class BalancedSamplerTests(unittest.TestCase):
    def test_every_prefix_is_balanced_and_every_epoch_is_complete(self):
        for ns, no in [(1, 1), (1, 5), (4, 1), (3, 7), (9, 2)]:
            with self.subTest(n_subjects=ns, n_objects=no):
                sampler = BalancedSampler(ns, no, seed=42)
                size = ns * no
                pairs = sampler.draw(3 * size + 1)
                self.assertEqual(len(pairs), 3 * size + 1)
                counts = [0] * ns
                for subject, obj in pairs:
                    self.assertIs(type(subject), int)
                    self.assertIs(type(obj), int)
                    counts[subject] += 1
                    self.assertLessEqual(max(counts) - min(counts), 1)
                for start in range(0, 3 * size, size):
                    self.assertCountEqual(
                        pairs[start : start + size], itertools.product(range(ns), range(no))
                    )

    def test_shuffle_and_batch_size_independence(self):
        sampler = BalancedSampler(3, 7, 123)
        pairs = sampler.draw(4) + sampler.draw(8) + sampler.draw(30)
        self.assertEqual(pairs, BalancedSampler(3, 7, 123).draw(42))
        self.assertNotEqual(pairs, BalancedSampler(3, 7, 124).draw(42))
        self.assertNotEqual(pairs[:21], pairs[21:])
        subjects = [s for s, _ in pairs]
        rounds = {tuple(subjects[i : i + 3]) for i in range(0, len(subjects), 3)}
        self.assertGreater(len(rounds), 1)
        orders = {tuple(i for sub, i in pairs[:21] if sub == s) for s in range(3)}
        self.assertEqual(len(orders), 3)

    def test_checkpoint_resume_mid_round_and_across_epochs(self):
        for offset in (0, 1, 20, 21, 43):
            with self.subTest(offset=offset):
                initial = BalancedSampler(3, 7, 1)
                if offset:
                    initial.draw(offset)
                state = initial.state_dict()
                expected = initial.draw(55)
                self.assertEqual(state["drawn"], offset)
                buf = io.BytesIO()
                torch.save(state, buf)
                buf.seek(0)
                restored = BalancedSampler(3, 7, 1)
                restored.draw(10)
                restored.load_state_dict(torch.load(buf, weights_only=True))
                self.assertEqual(restored.draw(5) + restored.draw(50), expected)
                self.assertEqual(restored.state_dict(), initial.state_dict())

    def test_no_global_rng_changes(self):
        cpu = torch.get_rng_state()
        py = random.getstate()
        np_state = np.random.get_state()
        sampler = BalancedSampler(3, 7, 0)
        sampler.draw(70)
        self.assertTrue(torch.equal(cpu, torch.get_rng_state()))
        self.assertEqual(py, random.getstate())
        np.testing.assert_equal(np_state, np.random.get_state())

    def test_invalid_parameters_and_checkpoint_rejection(self):
        for values in ((0, 1, 1), (1, -1, 1), (False, 3, 1), (1, 3.5, 1), (1, 1, 2**32)):
            with self.assertRaises(ValueError):
                BalancedSampler(*values)
        sampler = BalancedSampler(3, 7, 0)
        sampler.draw(8)
        valid = sampler.state_dict()
        for count in (0, -1, 0.5, True):
            with self.assertRaises(ValueError):
                sampler.draw(count)
        for state in (
            None,
            {},
            dict(valid, version=2),
            dict(valid, seed=1),
            dict(valid, n_objects=8),
            dict(valid, n_subjects=2),
            dict(valid, drawn=-1),
            dict(valid, drawn=0.5),
            dict(valid, drawn=False),
            dict(valid, extra=0),
        ):
            with self.assertRaises(ValueError):
                sampler.load_state_dict(state)
        self.assertEqual(sampler.state_dict(), valid)
