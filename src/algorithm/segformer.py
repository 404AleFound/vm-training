"""SegFormer-B0 with a hierarchical Mix Transformer encoder and an MLP decoder.

author: Ale
date: 2026-12-26
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.common.types import SSegPred


class _MixBlock(nn.Module):
    def __init__(self, dim: int, heads: int, reduction: int, drop_path: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.reduce = (
            nn.Conv2d(dim, dim, reduction, stride=reduction) if reduction > 1 else None
        )
        self.norm_kv = nn.LayerNorm(dim, eps=1e-6) if reduction > 1 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, 4 * dim, 1),
            nn.Conv2d(4 * dim, 4 * dim, 3, padding=1, groups=4 * dim),
            nn.GELU(),
            nn.Conv2d(4 * dim, dim, 1),
        )
        self.drop_path = drop_path

    def _drop_path(self, x: Tensor) -> Tensor:
        if not self.training or self.drop_path == 0:
            return x
        # 每张图共享一个随机门，整条残差路径一起保留或丢弃。
        return x * F.dropout(x.new_ones((x.size(0), 1, 1)), p=self.drop_path)

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        batch, _, channels = x.shape
        query = self.norm1(x)
        kv = query
        if self.reduce is not None:
            spatial = query.transpose(1, 2).reshape(batch, channels, height, width)
            kv = self.norm_kv(self.reduce(spatial).flatten(2).transpose(1, 2))
        attended, _ = self.attention(query, kv, kv, need_weights=False)
        x = x + self._drop_path(attended)
        spatial = self.norm2(x).transpose(1, 2).reshape(batch, channels, height, width)
        return x + self._drop_path(self.ffn(spatial).flatten(2).transpose(1, 2))


class _Stage(nn.Module):
    def __init__(
        self, cin: int, dim: int, heads: int, reduction: int, index: int
    ) -> None:
        super().__init__()
        kernel, stride = (7, 4) if index == 0 else (3, 2)
        self.patch = nn.Conv2d(cin, dim, kernel, stride=stride, padding=kernel // 2)
        self.norm_in = nn.LayerNorm(dim, eps=1e-6)
        self.blocks = nn.ModuleList(
            _MixBlock(dim, heads, reduction, drop_path=0.1 * (2 * index + i) / 7)
            for i in range(2)
        )
        self.norm_out = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x: Tensor) -> Tensor:
        x = self.patch(x)
        batch, channels, height, width = x.shape
        tokens = self.norm_in(x.flatten(2).transpose(1, 2))
        for block in self.blocks:
            tokens = block(tokens, height, width)
        return (
            self.norm_out(tokens)
            .transpose(1, 2)
            .reshape(batch, channels, height, width)
        )


class SegFormer(nn.Module):
    num_classes = 2

    def __init__(self) -> None:
        super().__init__()
        self.stages = nn.ModuleList(
            [
                _Stage(3, 32, heads=1, reduction=8, index=0),
                _Stage(32, 64, heads=2, reduction=4, index=1),
                _Stage(64, 160, heads=5, reduction=2, index=2),
                _Stage(160, 256, heads=8, reduction=1, index=3),
            ]
        )
        self.projections = nn.ModuleList(
            nn.Conv2d(c, 256, 1) for c in (32, 64, 160, 256)
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(4 * 256, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(256, self.num_classes, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        size = x.shape[-2:]
        features: list[Tensor] = []
        for stage, project in zip(self.stages, self.projections, strict=True):
            x = stage(x)
            feature = project(x)
            if features:
                feature = F.interpolate(
                    feature,
                    size=features[0].shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            features.append(feature)
        logits = self.decoder(torch.cat(features, dim=1))
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)

    def postprocess(self, outputs: Tensor) -> list[SSegPred]:
        return [SSegPred(mask) for mask in outputs.argmax(dim=1)]
