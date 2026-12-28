"""BiSeNet V2 with bilateral guided aggregation for semantic segmentation.

author: Ale
date: 2026-12-26
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.common.types import SSegPred


def _conv(
    cin: int,
    cout: int,
    kernel: int = 3,
    stride: int = 1,
    groups: int = 1,
    act: bool = True,
) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(cout),
    ]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def _resize(x: Tensor, ref: Tensor) -> Tensor:
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


class _Stem(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = _conv(3, 16, stride=2)
        self.left = nn.Sequential(_conv(16, 8, 1), _conv(8, 16, stride=2))
        self.right = nn.MaxPool2d(3, 2, 1)
        self.fuse = _conv(32, 16)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv(x)
        return self.fuse(torch.cat((self.left(x), self.right(x)), dim=1))


class _GatherExpansion(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        super().__init__()
        mid = cin * 6
        layers: list[nn.Module] = [
            _conv(cin, cin),
            _conv(cin, mid, stride=stride, groups=cin, act=stride == 1),
        ]
        self.shortcut: nn.Module = nn.Identity()
        if stride == 2:
            layers.append(_conv(mid, mid, groups=mid))
            self.shortcut = nn.Sequential(
                _conv(cin, cin, stride=2, groups=cin, act=False),
                _conv(cin, cout, 1, act=False),
            )
        self.main = nn.Sequential(*layers, _conv(mid, cout, 1, act=False))

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.main(x) + self.shortcut(x))


class _ContextEmbedding(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.GroupNorm(1, 128),
            nn.Conv2d(128, 128, 1),
            nn.ReLU(inplace=True),
        )
        self.fuse = _conv(128, 128)

    def forward(self, x: Tensor) -> Tensor:
        return self.fuse(x + self.context(x))


def _separable() -> nn.Sequential:
    return nn.Sequential(
        _conv(128, 128, groups=128, act=False),
        nn.Conv2d(128, 128, 1, bias=False),
    )


class _BGA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.detail_high = _separable()
        self.detail_low = nn.Sequential(
            _conv(128, 128, stride=2, act=False), nn.AvgPool2d(3, 2, 1)
        )
        self.gate_high = _conv(128, 128, act=False)
        self.gate_low = _separable()
        self.fuse = _conv(128, 128)

    def forward(self, detail: Tensor, semantic: Tensor) -> Tensor:
        # 两条门控路径分别在 1/8 和 1/32 分辨率上融合细节与语义。
        high = (
            self.detail_high(detail)
            * _resize(self.gate_high(semantic), detail).sigmoid()
        )
        low = self.detail_low(detail) * self.gate_low(semantic).sigmoid()
        return self.fuse(high + _resize(low, detail))


class BiSeNetV2(nn.Module):
    num_classes = 2

    def __init__(self) -> None:
        super().__init__()
        self.detail = nn.Sequential(
            _conv(3, 64, stride=2),
            _conv(64, 64),
            _conv(64, 64, stride=2),
            _conv(64, 64),
            _conv(64, 64),
            _conv(64, 128, stride=2),
            _conv(128, 128),
            _conv(128, 128),
        )
        self.semantic = nn.Sequential(
            _Stem(),
            _GatherExpansion(16, 32, 2),
            _GatherExpansion(32, 32),
            _GatherExpansion(32, 64, 2),
            _GatherExpansion(64, 64),
            _GatherExpansion(64, 128, 2),
            _GatherExpansion(128, 128),
            _GatherExpansion(128, 128),
            _GatherExpansion(128, 128),
            _ContextEmbedding(),
        )
        self.bga = _BGA()
        self.decode_head = nn.Sequential(
            _conv(128, 1024),
            nn.Dropout2d(0.1),
            nn.Conv2d(1024, self.num_classes, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        fused = self.bga(self.detail(x), self.semantic(x))
        return _resize(self.decode_head(fused), x)

    def postprocess(self, outputs: Tensor) -> list[SSegPred]:
        return [SSegPred(mask) for mask in outputs.argmax(dim=1)]
