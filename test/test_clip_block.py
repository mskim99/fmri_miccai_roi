"""OpenCLIP tail extraction and offline restoration, with no external weights."""

import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from train.clip_block import CLIPTail, load_pair, load_text


def tiny_clip(out_dim=5):
    model = nn.Module()
    model.visual = nn.Module()
    for tower, width in ((model, 8), (model.visual, 12)):
        block = nn.Module()
        block.ln_1 = nn.LayerNorm(width)
        block.attn = nn.MultiheadAttention(width, 2, batch_first=True)
        block.ln_2 = nn.LayerNorm(width)
        block.mlp = nn.Sequential(
            nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width)
        )
        block.ls_1 = nn.Identity()
        block.ls_2 = nn.Identity()
        tower.transformer = nn.Module()
        tower.transformer.resblocks = nn.ModuleList([nn.Identity(), block])
    model.ln_final = nn.LayerNorm(8)
    model.text_projection = nn.Parameter(torch.randn(8, out_dim))
    model.visual.ln_post = nn.LayerNorm(12)
    model.visual.proj = nn.Parameter(torch.randn(12, out_dim))
    return model


def _reference(tower, x, causal):
    block = tower.transformer.resblocks[-1]
    mask = None
    if causal:
        mask = torch.ones(x.size(1), x.size(1), dtype=torch.bool).triu(1)
    y = block.ln_1(x)
    if not block.attn.batch_first:
        y = y.transpose(0, 1)
    attention = block.attn(y, y, y, attn_mask=mask, need_weights=False)[0]
    x = x + (attention if block.attn.batch_first else attention.transpose(0, 1))
    x = x + block.mlp(block.ln_2(x))
    projected = tower.text_projection if causal else tower.proj
    hidden = (tower.ln_final if causal else tower.ln_post)(x)
    return projected(hidden) if isinstance(projected, nn.Linear) else hidden @ projected


class CLIPBlockTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(109)
        self.teacher = tiny_clip()
        self.create = Mock(return_value=self.teacher)

    def _pair(self):
        fake = SimpleNamespace(create_model=self.create)
        with patch.dict(sys.modules, {"open_clip": fake}):
            return load_pair("ViT-H-14", "local.pt", 2)

    def test_text_only_initialization_without_image_teacher(self):
        from preprocess import SYN, CLASSES

        del self.teacher.visual
        ids = torch.arange(len(SYN)).view(-1, 1)
        tokens = Mock(return_value=ids)
        embeddings = torch.randn(len(SYN), 5)
        self.teacher.encode_text = Mock(return_value=embeddings)
        self.teacher.encode_image = Mock(side_effect=AssertionError("Unexpected image input"))
        fake = SimpleNamespace(create_model=self.create, get_tokenizer=Mock(return_value=tokens))
        with patch.dict(sys.modules, {"open_clip": fake}):
            spec, tail, text = load_text("ViT-H-14", "local.pt", 2)
        tokens.assert_called_once_with([f"a 3D object of {CLASSES[s]}" for s in SYN])
        self.teacher.encode_text.assert_called_once_with(ids)
        self.teacher.encode_image.assert_not_called()
        self.assertTrue(spec["causal"])
        self.assertEqual(spec["rank"], 2)
        torch.testing.assert_close(text, nn.functional.normalize(embeddings, dim=1))
        x = torch.randn(2, 7, tail.width)
        torch.testing.assert_close(tail(x), _reference(self.teacher, x, True))

    def test_initial_parity_and_complete_offline_checkpoint(self):
        specs, text, vision = self._pair()
        self.create.assert_called_once_with(
            "ViT-H-14",
            device="cpu",
            precision="fp32",
            pretrained="local.pt",
            require_pretrained=True,
        )
        for key, tail, tower in (
            ("text", text, self.teacher),
            ("vision", vision, self.teacher.visual),
        ):
            x = torch.randn(2, 4, tail.width)
            expected = _reference(tower, x, key == "text")
            torch.testing.assert_close(tail(x), expected)
            with torch.no_grad():
                tower.transformer.resblocks[-1].attn.in_proj_weight.zero_()
                tail.q_lora[1].weight.fill_(0.12)
                tail.v_lora[1].weight.fill_(-0.2)
            with patch.dict(sys.modules, {"open_clip": None}):
                restored = CLIPTail(**json.loads(json.dumps(specs[key])))
                restored.load_state_dict(tail.state_dict(), strict=True)
                torch.testing.assert_close(restored(x), tail(x), atol=0, rtol=0)
            self.assertFalse(torch.equal(tail(x), expected))
            self.assertGreater(tail.qkv.weight.abs().sum().item(), 0)

    def test_only_qv_can_change_and_gradients_reach_the_input(self):
        _, text, vision = self._pair()
        for tail in (text, vision):
            trainable = {p for p in tail.parameters() if p.requires_grad}
            self.assertSetEqual(trainable, set(tail.lora_parameters()))
            self.assertEqual(sum(p.numel() for p in trainable), 4 * tail.width * 2)
            x = torch.randn(3, 4, tail.width, requires_grad=True)
            tail(x)[:, -1].square().sum().backward()
            for up in (tail.q_lora[1], tail.v_lora[1]):
                self.assertGreater(up.weight.grad.abs().sum().item(), 0)
            self.assertGreater(x.grad[:, :-1].abs().sum().item(), 0)
            self.assertTrue(all(p.grad is None for p in tail.parameters() if not p.requires_grad))

    def test_installed_openclip_with_local_tiny_state(self):
        # Exercise the real library's naming and tensor layout without fetching a checkpoint.
        try:
            from open_clip.model import CLIP
        except ModuleNotFoundError as exc:
            if exc.name == "open_clip":
                self.skipTest("OpenCLIP not installed")
            raise
        model = CLIP(
            embed_dim=16,
            vision_cfg=dict(image_size=16, patch_size=8, width=64, layers=1),
            text_cfg=dict(context_length=4, vocab_size=128, width=64, heads=2, layers=1),
        )
        self.create.return_value = model
        _, text, vision = self._pair()
        x = torch.randn(2, 4, 64)
        torch.testing.assert_close(text(x), _reference(model, x, True))
        torch.testing.assert_close(vision(x), _reference(model.visual, x, False))

    def test_reject_missing_teacher_and_unsupported_architecture(self):
        with self.assertRaises(ValueError):
            load_pair("ViT-H-14", "", 2)
        with self.assertRaises(ValueError):
            CLIPTail(8, 3, 5, 1, False)
        self.teacher.visual.transformer.resblocks[-1].mlp[1] = nn.ReLU()
        with self.assertRaisesRegex(ValueError, "ViT-H-14"):
            self._pair()
