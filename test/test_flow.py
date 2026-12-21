"""CPU tests of D with the real latent/token layout and a minimal TRELLIS stand-in."""

import sys
import unittest
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from train.flow import (
    adapter_state,
    apply_adapters,
    build_flow,
    flow_loss,
    load_adapter_state,
)
from train.g33_feat import TOKEN_SHAPE
from train.shape_targets import LATENT_SHAPE


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross_attn = nn.Module()
        self.cross_attn.to_q = nn.Linear(8, 8)
        self.cross_attn.to_kv = nn.Linear(1024, 16)

    def forward(self, x, cond):
        attn = self.cross_attn
        k, v = attn.to_kv(cond).chunk(2, dim=-1)
        return attn.to_q(x) + k.sigmoid() * v


class TinyFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_Block()])

    def forward(self, x, timestep, cond):
        features = x.mean((2, 3, 4)) + timestep[:, None] / 1000
        out = self.blocks[0](features, cond.mean(1))
        return x + out[:, :, None, None, None]


@contextmanager
def fake_trellis(base):
    load = Mock(side_effect=lambda _: deepcopy(base))
    trellis = SimpleNamespace(models=SimpleNamespace(from_pretrained=load))
    # Preserve imports performed lazily by torch.optim during a training run.
    absent = object()
    previous = sys.modules.get("trellis", absent)
    sys.modules["trellis"] = trellis
    try:
        with patch("inference._trellis_class"):
            yield load
    finally:
        if previous is absent:
            sys.modules.pop("trellis", None)
        else:
            sys.modules["trellis"] = previous


class FlowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)
        self.args = SimpleNamespace(
            model="local/trellis/",
            trellis_repo=None,
            device="cpu",
            rank=2,
            alpha=6.0,
            tok_noise=0.1,
            p_uncond=0.0,
            grad_ckpt=True,
            bf16=True,
        )
        self.clean = torch.randn(2, *LATENT_SHAPE)
        self.cond = torch.randn(2, *TOKEN_SHAPE)
        self.base = TinyFlow()

    def _build(self):
        with fake_trellis(self.base) as load:
            flow = build_flow(self.args)
        load.assert_called_once_with("local/trellis/ckpts/ss_flow_img_dit_L_16l8_fp16")
        return flow

    def test_native_checkpoint_flag_and_fp16_base_conversion(self):
        self.base.half()
        self.base.convert_to_fp32 = Mock()
        for enabled in (True, False):
            self.base.blocks[0].use_checkpoint = not enabled
            self.args.grad_ckpt = enabled
            flow = self._build()
            flow.convert_to_fp32.assert_called_once_with()
            self.assertEqual(flow.blocks[0].use_checkpoint, enabled)
            self.assertTrue(all(p.dtype == torch.float32 for p in flow.parameters()))

    def test_only_qv_and_tokens_get_gradients_with_checkpointing(self):
        flow = self._build()
        cond = self.cond.bfloat16().requires_grad_()
        trainable = {k: p for k, p in flow.named_parameters() if p.requires_grad}
        self.assertEqual(set(trainable), set(adapter_state(flow)))
        self.assertEqual(len(trainable), 4)
        opt = torch.optim.SGD(trainable.values(), lr=0.1)
        # Zero-initialized B makes A's first gradient zero. Both must learn on step two.
        for _ in range(2):
            opt.zero_grad()
            cond.grad = None
            loss = flow_loss(flow, self.clean, cond, self.args)
            self.assertEqual(loss.shape, (2,))
            loss.mean().backward()
            opt.step()
            self.assertGreater(cond.grad.norm(), 0)
        for name, p in flow.named_parameters():
            if p.requires_grad:
                self.assertGreater(p.grad.norm(), 0, name)
            else:
                self.assertIsNone(p.grad)

    def test_validation_uses_local_rng_exact_timestep_and_velocity(self):
        self.args.p_uncond = 1.0
        state = torch.get_rng_state()
        capture = Mock(return_value=torch.zeros_like(self.clean))
        loss = flow_loss(
            capture, self.clean, self.cond, self.args, generator=torch.Generator().manual_seed(5)
        )
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        rng = torch.Generator().manual_seed(5)
        t = (torch.randn(2, generator=rng) + 1).sigmoid()
        noise = torch.randn(self.clean.shape, generator=rng)
        noisy, timestep, tokens = capture.call_args.args
        torch.testing.assert_close(timestep, t * 1000)
        torch.testing.assert_close(tokens, self.cond)
        t = t.view(-1, 1, 1, 1, 1)
        torch.testing.assert_close(noisy, (1 - t) * self.clean + (1e-5 + 0.99999 * t) * noise)
        expected = (0.99999 * noise - self.clean).square().flatten(1).mean(1)
        torch.testing.assert_close(loss, expected)

        original = self.cond.clone()
        flow_loss(capture, self.clean, self.cond, self.args)
        self.assertEqual(capture.call_args.args[2].count_nonzero(), 0)
        self.args.p_uncond = 0.0
        flow_loss(capture, self.clean, self.cond, self.args)
        self.assertFalse(torch.equal(capture.call_args.args[2], original))
        torch.testing.assert_close(self.cond, original)

    def test_resume_and_merge_match_training_with_unchanged_key_and_bias(self):
        self.args.grad_ckpt = False
        flow = self._build()
        inputs = (self.clean, torch.tensor([100.0, 300.0]), self.cond)
        vanilla = self.base(*inputs)
        torch.testing.assert_close(flow(*inputs), vanilla)
        state = adapter_state(flow)
        for tensor in state.values():
            self.assertEqual(tensor.device.type, "cpu")
            self.assertFalse(tensor.requires_grad)
            tensor.normal_(std=0.1)
        torch.testing.assert_close(flow(*inputs), vanilla)
        load_adapter_state(flow, state)
        adapted = flow(*inputs)
        self.assertFalse(torch.allclose(adapted, vanilla))
        for dtype in (torch.float32, torch.float16):
            base = deepcopy(self.base).to(dtype)
            attn = base.blocks[0].cross_attn
            original_k = attn.to_kv.weight[:8].clone()
            biases = [m.bias.clone() for m in (attn.to_q, attn.to_kv)]
            result = apply_adapters(base, state, self.args.rank, self.args.alpha)
            self.assertIs(result, base)
            self.assertTrue(torch.equal(attn.to_kv.weight[:8], original_k))
            for layer, bias in zip((attn.to_q, attn.to_kv), biases):
                self.assertTrue(torch.equal(layer.bias, bias))
                self.assertEqual(layer.weight.dtype, dtype)
            with self.assertRaisesRegex(ValueError, "already merged"):
                apply_adapters(base, state, 2, 6.0)
            if dtype == torch.float32:
                torch.testing.assert_close(base(*inputs), adapted)
            else:
                torch.testing.assert_close(base.float()(*inputs), adapted, atol=0.001, rtol=0.001)

    def test_invalid_state_rejected_before_mutating_base(self):
        flow = self._build()
        state = adapter_state(flow)
        initial = deepcopy(self.base.state_dict())
        for tensor in state.values():
            tensor.fill_(0.1)
        name = list(state)[-1]
        for bad in (
            {},
            dict(state, unexpected=torch.ones(1)),
            {**state, name: state[name][:1]},
            {**state, name: torch.full_like(state[name], float("nan"))},
            {**state, name: torch.full_like(state[name], 1e50, dtype=torch.float64)},
        ):
            with self.assertRaises(ValueError):
                load_adapter_state(flow, bad)
            with self.assertRaises(ValueError):
                apply_adapters(self.base, bad, 2, 6.0)
        for rank, alpha in ((0, 1), (3, 1), (2, -1), (2, float("nan"))):
            with self.assertRaises(ValueError):
                apply_adapters(self.base, state, rank, alpha)
        torch.testing.assert_close(self.base.state_dict(), initial)

    def test_bad_latents_tokens_and_predictions(self):
        for clean, cond in (
            (self.clean[:, :1], self.cond),
            (self.clean.long(), self.cond),
            (self.clean, self.cond[:1]),
            (self.clean * float("nan"), self.cond),
            (self.clean, self.cond * float("inf")),
        ):
            with self.assertRaises(ValueError):
                flow_loss(self.base, clean, cond, self.args)
        for bad in (self.clean[:1], self.clean * float("nan")):
            with self.assertRaises(ValueError):
                flow_loss(Mock(return_value=bad), self.clean, self.cond, self.args)
