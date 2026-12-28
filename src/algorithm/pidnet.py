"""PIDNet-S with proportional, integral and derivative branches for semantic segmentation.

author: Ale
date: 2026-12-26
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.common.types import SSegPred


def _resize(x: Tensor, ref: Tensor) -> Tensor:
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


def _conv(cin: int, cout: int, kernel: int = 1, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(cout),
    )


def _pre_conv(cin: int, cout: int, kernel: int = 1, groups: int = 1) -> nn.Sequential:
    # 深层和金字塔池化分支可能只有一个空间位置，按通道分组不依赖批大小。
    return nn.Sequential(
        nn.GroupNorm(8, cin),
        nn.ReLU(),
        nn.Conv2d(cin, cout, kernel, padding=kernel // 2, groups=groups, bias=False),
    )


class _BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        super().__init__()
        self.main = nn.Sequential(
            _conv(cin, cout, 3, stride), nn.ReLU(), _conv(cout, cout, 3)
        )
        self.skip = (
            _conv(cin, cout, 1, stride) if cin != cout or stride != 1 else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.main(x) + self.skip(x)


def _stage(cin: int, cout: int, count: int = 2, stride: int = 1) -> nn.Sequential:
    layers: list[nn.Module] = [_BasicBlock(cin, cout, stride)]
    for _ in range(1, count):
        layers.extend((nn.ReLU(), _BasicBlock(cout, cout)))
    return nn.Sequential(*layers)


class _Bottleneck(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        super().__init__()
        mid = cout // 2
        self.main = nn.Sequential(
            nn.Conv2d(cin, mid, 1, bias=False),
            nn.GroupNorm(8, mid),
            nn.ReLU(),
            nn.Conv2d(mid, mid, 3, stride, padding=1, bias=False),
            nn.GroupNorm(8, mid),
            nn.ReLU(),
            nn.Conv2d(mid, cout, 1, bias=False),
            nn.GroupNorm(8, cout),
        )
        self.skip = (
            nn.Identity()
            if cin == cout and stride == 1
            else nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.GroupNorm(8, cout)
            )
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.main(x) + self.skip(x)


class _PagFM(nn.Module):
    def __init__(self, cin: int) -> None:
        super().__init__()
        self.compress = _conv(cin, 64)
        self.key = _conv(64, 32)
        self.query = _conv(64, 32)

    def forward(self, p: Tensor, i: Tensor) -> Tensor:
        i = self.compress(i)
        gate = (
            (self.key(p) * _resize(self.query(i), p)).sum(dim=1, keepdim=True).sigmoid()
        )
        return (1 - gate) * p + gate * _resize(i, p)


class _PAPPM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base = _pre_conv(512, 96)
        pools = (
            nn.AvgPool2d(5, 2, 2),
            nn.AvgPool2d(9, 4, 4),
            nn.AvgPool2d(17, 8, 8),
            nn.AdaptiveAvgPool2d(1),
        )
        self.scales = nn.ModuleList(
            nn.Sequential(pool, _pre_conv(512, 96)) for pool in pools
        )
        self.process = _pre_conv(4 * 96, 4 * 96, 3, groups=4)
        self.compress = _pre_conv(5 * 96, 128)
        self.shortcut = _pre_conv(512, 128)

    def forward(self, x: Tensor) -> Tensor:
        base = self.base(x)
        scales = [_resize(scale(x), base) + base for scale in self.scales]
        out = self.process(torch.cat(scales, dim=1))
        return self.compress(torch.cat((base, out), dim=1)) + self.shortcut(x)


class _LightBag(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv_p = _conv(128, 128)
        self.conv_i = _conv(128, 128)

    def forward(self, p: Tensor, i: Tensor, d: Tensor) -> Tensor:
        edge = d.sigmoid()
        return self.conv_p(p + (1 - edge) * i) + self.conv_i(i + edge * p)


class PIDNet(nn.Module):
    num_classes = 2

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            _conv(3, 32, 3, 2),
            nn.ReLU(),
            _conv(32, 32, 3, 2),
            nn.ReLU(),
            _stage(32, 32),
            nn.ReLU(),
            _stage(32, 64, stride=2),
            nn.ReLU(),
        )
        self.i3 = nn.Sequential(_stage(64, 128, 3, stride=2), nn.ReLU())
        self.i4 = nn.Sequential(_stage(128, 256, 3, stride=2), nn.ReLU())
        self.i5 = nn.Sequential(
            _Bottleneck(256, 512, 2), nn.ReLU(), _Bottleneck(512, 512), _PAPPM()
        )

        self.p3 = _stage(64, 64)
        self.p4 = _stage(64, 64)
        self.p5 = _Bottleneck(64, 128)
        self.pag3 = _PagFM(128)
        self.pag4 = _PagFM(256)

        self.d3 = _BasicBlock(64, 32)
        self.d4 = _Bottleneck(32, 64)
        self.d5 = _Bottleneck(64, 128)
        self.diff3 = _conv(128, 32, 3)
        self.diff4 = _conv(256, 64, 3)

        self.bag = _LightBag()
        self.head = nn.Sequential(
            _pre_conv(128, 128, 3),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, self.num_classes, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        shared = self.stem(x)
        # I 逐级下采样；P 和 D 的高宽始终与共享特征一致，约为输入的 1/8。
        i = self.i3(shared)
        p = self.pag3(self.p3(shared), i)
        d = self.d3(shared) + _resize(self.diff3(i), shared)

        i = self.i4(i)
        p = self.pag4(self.p4(F.relu(p)), i)
        d = self.d4(F.relu(d)) + _resize(self.diff4(i), shared)

        p = self.p5(F.relu(p))
        d = self.d5(F.relu(d))
        i = _resize(self.i5(i), shared)
        logits = self.head(self.bag(p, i, d))
        return F.interpolate(
            logits, size=x.shape[-2:], mode="bilinear", align_corners=True
        )

    def postprocess(self, outputs: Tensor) -> list[SSegPred]:
        return [SSegPred(mask) for mask in outputs.argmax(dim=1)]
