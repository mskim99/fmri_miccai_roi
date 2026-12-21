"""Frozen fMRI ViT and checkpoint validation for G33.

Run this file with --check-encoder PATH to validate a checkpoint on CPU.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from zipfile import is_zipfile

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class EncoderConfig:
    """Default MinD-3D++ ViT parameters, matching the original mind3d_pp.yaml."""

    patch_size: int = 16
    image_size: tuple[int, int] = (256, 256)
    embed_dim: int = 1024
    num_heads: int = 16
    drop_rate: float = 0.01
    in_chans: int = 1
    encoder_depth: int = 24


def encoder_config(repo=None):
    """Read the fMRI ViT configuration from the selected YAML file."""
    from omegaconf import OmegaConf

    source = Path(repo).expanduser() if repo is not None else ROOT
    if source.is_dir():
        source = source / "mind3d_pp.yaml"
    if not source.is_file():
        raise FileNotFoundError(f"Missing encoder YAML: {source}")
    return OmegaConf.load(source).model.params.fmri_encoder_config


def autocast(device):
    enabled = torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled)


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """Encode horizontal positions first, matching the original patch ordering."""
    if embed_dim % 4:
        raise ValueError("The embedding dimension must be divisible by four.")
    height, width = grid_size
    grid_x, grid_y = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    n = embed_dim // 4
    omega = 1.0 / (10000 ** (np.arange(n, dtype=np.float64) / n))

    def encode(axis):
        angles = np.einsum("m,d->md", axis.reshape(-1), omega)
        return np.concatenate([np.sin(angles), np.cos(angles)], axis=1)

    positions = np.concatenate([encode(grid_x), encode(grid_y)], axis=1)
    if cls_token:
        positions = np.concatenate([np.zeros((1, embed_dim)), positions], axis=0)
    return positions


class PatchEmbed2D(nn.Module):
    """Project non-overlapping patches of an fMRI frame into a token sequence."""

    def __init__(self, img_size, patch_size, in_chans, embed_dim):
        super().__init__()
        self.img_size = img_size
        if any(size % patch_size for size in img_size):
            raise ValueError("Each image dimension must be divisible by the patch size.")
        self.num_h, self.num_w = (size // patch_size for size in img_size)
        self.num_patches = self.num_h * self.num_w
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        if x.shape[-2:] != self.img_size:
            raise ValueError(f"Expected frames of size {self.img_size}, got {tuple(x.shape[-2:])}.")
        return self.proj(x).flatten(2).transpose(1, 2).contiguous()


class fMRI_Encoder(nn.Module):
    """Return the normalized CLS and patch tokens of each input frame."""

    def __init__(self, config):
        super().__init__()
        from timm.models.vision_transformer import Block as TransBlock

        dim = config.embed_dim
        drop = config.drop_rate
        self.patch_embed = PatchEmbed2D(
            tuple(config.image_size), config.patch_size, config.in_chans, dim
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.patch_embed.num_patches + 1, dim), requires_grad=False
        )
        self.blocks = nn.ModuleList(
            TransBlock(
                dim,
                config.num_heads,
                mlp_ratio=4.0,
                qkv_bias=True,
                proj_drop=drop,
                attn_drop=drop,
                drop_path=drop,
                norm_layer=nn.LayerNorm,
            )
            for _ in range(config.encoder_depth)
        )
        self.norm = nn.LayerNorm(dim)

        self.initialize_weights()

    @torch.no_grad()
    def initialize_weights(self):
        grid = (self.patch_embed.num_h, self.patch_embed.num_w)
        pos = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], grid, cls_token=True)
        self.pos_embed.copy_(torch.from_numpy(pos).float().unsqueeze(0))
        weight = self.patch_embed.proj.weight
        nn.init.xavier_uniform_(weight.view(weight.shape[0], -1))
        nn.init.normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def forward_encoder_wo_pred(self, x):
        x = self.patch_embed(x) + self.pos_embed[:, 1:, :]
        cls = self.cls_token + self.pos_embed[:, :1, :]
        x = torch.cat((cls.expand(x.shape[0], -1, -1), x), dim=1)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, x):
        return self.forward_encoder_wo_pred(x)


_ENCODER_WRAPPERS = {
    "model",
    "state_dict",
    "model_state_dict",
    "encoder_state_dict",
    "module",
    "_orig_mod",
    "net",
    "network",
    "backbone",
    "transformer",
    "encoder",
    "fmri_encoder",
    "fmri_model",
    "fmri_mae",
    "mae",
    "vit",
    "fmri",
}


def _encoder_groups(raw):
    """Group nested state dicts and dotted prefixes without mixing different networks."""
    if not isinstance(raw, Mapping):
        return {}, [f"top-level object type {type(raw).__name__}"]
    pending = [("root", raw)]
    visited = set()
    groups = {}
    examples = []
    while pending:
        location, mapping = pending.pop()
        if id(mapping) in visited:
            continue
        visited.add(id(mapping))
        for name, tensor in mapping.items():
            if not isinstance(name, str):
                continue
            if isinstance(tensor, Mapping) and name in _ENCODER_WRAPPERS:
                pending.append((f"{location}[{name!r}]", tensor))
                continue
            if not torch.is_tensor(tensor):
                continue
            if len(examples) < 4:
                examples.append(f"{name} {tuple(tensor.shape)}")
            # Public UKB weights may use module.transformer.*, MinD-3D++ uses
            # fmri_encoder.*. Preserve one complete namespace for each candidate.
            key = name
            while "." in key and key.partition(".")[0] in _ENCODER_WRAPPERS:
                key = key.partition(".")[2]
            prefix = name[: len(name) - len(key)]
            groups.setdefault((location, prefix), {})[key] = tensor
    if not examples:
        examples = [str(k)[:100] for k in list(raw)[:6]]
    return groups, examples


def _encoder_state(raw, encoder, path):
    """Validate the full ViT used for ROI encoding before loading it."""
    expected = encoder.state_dict()
    required = {k: v.shape for k, v in expected.items()}
    groups, examples = _encoder_groups(raw)
    matches, reports = [], []
    for (location, prefix), tensors in groups.items():
        found = required.keys() & tensors.keys()
        if not found:
            continue
        source = f"{location}, prefix={prefix!r}"
        missing = [key for key in required if key not in tensors]
        wrong = [
            f"{key} {tuple(tensors[key].shape)} vs expected {tuple(shape)}"
            for key, shape in required.items()
            if key in tensors and tensors[key].shape != shape
        ]
        extra_blocks = sorted(
            {
                k.split(".")[1]
                for k in tensors
                if k.startswith("blocks.")
                and k.split(".")[1].isdigit()
                and int(k.split(".")[1]) >= len(encoder.blocks)
            }
        )
        n = len(found) - len(wrong)
        report = f"{source}, required={n}/{len(required)}"
        if missing:
            report += f", missing={missing[:5]}"
        if wrong:
            report += f", shape mismatch={wrong[:3]}"
        if extra_blocks:
            report += f", extra encoder blocks={extra_blocks[:5]} (check encoder_depth)"
        reports.append((n, report))
        if not (missing or wrong or extra_blocks):
            matches.append((report, tensors))

    if not matches:
        best = max(reports)[1] if reports else f"required=0/{len(required)}"
        raise ValueError(f"{path}: no compatible fMRI encoder. {best}. Key examples: {examples}")
    if len(matches) != 1:
        raise ValueError(
            f"{path}: multiple compatible encoders. Select one: {[r for r, _ in matches]}"
        )
    report, tensors = matches[0]
    # Use only the ViT tensors. Pretraining-only heads are irrelevant to extraction.
    return {k: tensors[k] for k in expected}, report


def _read_encoder(path, cfg):
    # The full pretraining file can include many GB of optimizer and decoder
    # tensors. Map PyTorch zip checkpoints lazily and only copy the selected ViT.
    file = Path(path).expanduser()
    if not file.is_file():
        raise FileNotFoundError(f"{file} missing. Check the configured fMRI encoder path.")
    # Some PyTorch versions require a string filename when mmap is enabled.
    raw = torch.load(str(file), map_location="cpu", weights_only=True, mmap=is_zipfile(file))
    encoder = fMRI_Encoder(cfg)
    state, report = _encoder_state(raw, encoder, path)
    encoder.load_state_dict(state, strict=True)
    return encoder, report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check one frozen fMRI encoder on CPU.")
    parser.add_argument("--check-encoder", type=Path, required=True, metavar="CHECKPOINT")
    parser.add_argument("--config", type=Path, default=ROOT / "mind3d_pp.yaml")
    options = parser.parse_args()
    try:
        loaded, summary = _read_encoder(options.check_encoder, encoder_config(options.config))
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(f"Encoder OK | {options.check_encoder} | {summary}")
