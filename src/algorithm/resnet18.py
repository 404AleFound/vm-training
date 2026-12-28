"""ResNet-18 for image classification.

author: Ale
date: 2026-12-28
"""

import torch
from torch import Tensor
from torchvision.models.resnet import BasicBlock, ResNet

from src.common.types import ClsPred


class ResNet18(ResNet):
    def __init__(self, num_classes: int = 2) -> None:
        super().__init__(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)

    @torch.no_grad()
    def postprocess(self, outputs: Tensor) -> list[ClsPred]:
        if outputs.ndim == 1 or outputs.size(1) == 1:
            binary = outputs.flatten()
            outputs = torch.stack((torch.zeros_like(binary), binary), dim=1)
        scores = outputs.float().softmax(1)
        confidence, labels = scores.max(1)
        return [
            ClsPred(label, score, row)
            for label, score, row in zip(labels, confidence, scores, strict=True)
        ]
