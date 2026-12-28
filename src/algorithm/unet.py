"""U-Net with four skip connections for semantic segmentation.

author: Ale
date: 2026-12-26
"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.common.types import SSegPred


def _double_conv(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    num_classes = 2

    def __init__(self) -> None:
        super().__init__()
        self.encoders = nn.ModuleList(
            [
                _double_conv(3, 32),
                _double_conv(32, 64),
                _double_conv(64, 128),
                _double_conv(128, 256),
            ]
        )
        self.bottleneck = _double_conv(256, 512)
        widths = (256, 128, 64, 32)
        self.upsample = nn.ModuleList(
            nn.ConvTranspose2d(2 * c, c, 2, stride=2) for c in widths
        )
        self.decoders = nn.ModuleList(_double_conv(2 * c, c) for c in widths)
        self.classifier = nn.Conv2d(32, self.num_classes, 1)

    def forward(self, x: Tensor) -> Tensor:
        skips: list[Tensor] = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)

        x = self.bottleneck(x)
        for up, decoder, skip in zip(
            self.upsample, self.decoders, reversed(skips), strict=True
        ):
            # 池化会舍去奇数边长的末行或末列，由跳接特征确定上采样尺寸。
            x = up(x, output_size=skip.size())
            x = decoder(torch.cat((skip, x), dim=1))
        return self.classifier(x)

    def postprocess(self, outputs: Tensor) -> list[SSegPred]:
        return [SSegPred(mask) for mask in outputs.argmax(dim=1)]
