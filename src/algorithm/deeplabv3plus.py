"""DeepLabV3+ with a dilated ResNetV1c-18 encoder for semantic segmentation.

author: Ale
date: 2026-12-26
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.common.types import SSegPred


def _conv_bn(
    cin: int, cout: int, kernel: int = 3, stride: int = 1, dilation: int = 1
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            cin,
            cout,
            kernel,
            stride,
            padding=kernel // 2 * dilation,
            dilation=dilation,
            bias=False,
        ),
        nn.BatchNorm2d(cout),
    )


class _BasicBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1, dilation: int = 1) -> None:
        super().__init__()
        # 进入空洞卷积阶段时，第一层沿用上一阶段的膨胀率。
        first_dilation = max(1, dilation // 2) if cin != cout else dilation
        self.main = nn.Sequential(
            _conv_bn(cin, cout, stride=stride, dilation=first_dilation),
            nn.ReLU(inplace=True),
            _conv_bn(cout, cout, dilation=dilation),
        )
        self.skip = (
            _conv_bn(cin, cout, 1, stride)
            if cin != cout or stride != 1
            else nn.Identity()
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.relu(self.main(x) + self.skip(x))


def _project(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 1, bias=False),
        nn.GroupNorm(4, cout),
        nn.ReLU(inplace=True),
    )


def _separable(cin: int, cout: int, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            cin, cin, 3, padding=dilation, dilation=dilation, groups=cin, bias=False
        ),
        nn.GroupNorm(4, cin),
        nn.ReLU(inplace=True),
        _project(cin, cout),
    )


class _ASPP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), _project(512, 128))
        self.branches = nn.ModuleList(
            [
                _project(512, 128),
                _separable(512, 128, 12),
                _separable(512, 128, 24),
                _separable(512, 128, 36),
            ]
        )
        self.fuse = _project(5 * 128, 128)

    def forward(self, x: Tensor) -> Tensor:
        pooled = F.interpolate(
            self.pool(x), size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        features = [branch(x) for branch in self.branches]
        return self.fuse(torch.cat([pooled, *features], dim=1))


class DeepLabV3Plus(nn.Module):
    num_classes = 2

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            _conv_bn(3, 32, stride=2),
            nn.ReLU(inplace=True),
            _conv_bn(32, 32),
            nn.ReLU(inplace=True),
            _conv_bn(32, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(_BasicBlock(64, 64), _BasicBlock(64, 64))
        self.layer2 = nn.Sequential(
            _BasicBlock(64, 128, stride=2), _BasicBlock(128, 128)
        )
        self.layer3 = nn.Sequential(
            _BasicBlock(128, 256, dilation=2), _BasicBlock(256, 256, dilation=2)
        )
        self.layer4 = nn.Sequential(
            _BasicBlock(256, 512, dilation=4), _BasicBlock(512, 512, dilation=4)
        )
        self.aspp = _ASPP()
        self.low_level = _project(64, 12)
        self.decoder = nn.Sequential(
            _separable(128 + 12, 128),
            _separable(128, 128),
            nn.Dropout2d(0.1),
            nn.Conv2d(128, self.num_classes, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        low = self.layer1(self.stem(x))
        high = self.layer4(self.layer3(self.layer2(low)))
        context = F.interpolate(
            self.aspp(high), size=low.shape[-2:], mode="bilinear", align_corners=False
        )
        logits = self.decoder(torch.cat((self.low_level(low), context), dim=1))
        return F.interpolate(
            logits, size=x.shape[-2:], mode="bilinear", align_corners=False
        )

    def postprocess(self, outputs: Tensor) -> list[SSegPred]:
        return [SSegPred(mask) for mask in outputs.argmax(dim=1)]
