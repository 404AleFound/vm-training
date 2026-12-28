"""Check model losses and per-image predictions.

author: Ale
date: 2026-12-28
"""

import unittest

import torch
from torch.nn import functional as F
from torchvision.models import resnet18

from src.algorithm.bisenetv2 import BiSeNetV2
from src.algorithm.deeplabv3plus import DeepLabV3Plus
from src.algorithm.pidnet import PIDNet
from src.algorithm.resnet18 import ResNet18
from src.algorithm.segformer import SegFormer
from src.algorithm.unet import UNet
from src.common.types import ClsPred, SSegPred
from src.training.loss import ClsLoss, SegLoss

SEGMENTATION_MODELS = (BiSeNetV2, DeepLabV3Plus, PIDNet, SegFormer, UNet)


class ModelTests(unittest.TestCase):
    def test_classification(self) -> None:
        model = ResNet18(num_classes=3)
        model.load_state_dict(resnet18(num_classes=3).state_dict())
        outputs = model(torch.randn(2, 3, 64, 64))
        targets = torch.tensor([0, 2])
        loss = ClsLoss.CrossEntropy()(outputs, targets)
        torch.testing.assert_close(loss, F.cross_entropy(outputs, targets))
        loss.backward()
        preds = model.postprocess(outputs)
        self.assertIsInstance(preds[0], ClsPred)
        torch.testing.assert_close(torch.stack([p.scores for p in preds]), outputs.softmax(1))

    def test_segmentation(self) -> None:
        images = torch.randn(2, 3, 64, 64)
        targets = torch.randint(2, (2, 64, 64))
        targets[0, 0] = 255
        for cls in SEGMENTATION_MODELS:
            with self.subTest(model=cls.__name__):
                model = cls()
                outputs = model(images)
                self.assertEqual(outputs.shape, (2, model.num_classes, 64, 64))
                loss = SegLoss.CrossEntropy(ignore_index=255)(outputs, targets)
                torch.testing.assert_close(loss, F.cross_entropy(outputs, targets, ignore_index=255))
                loss.backward()
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        self.assertIsNotNone(param.grad, name)
                preds = model.postprocess(outputs)
                self.assertIsInstance(preds[0], SSegPred)
                torch.testing.assert_close(torch.stack([p.mask for p in preds]), outputs.argmax(1))

    @torch.inference_mode()
    def test_segmentation_odd_image_size(self) -> None:
        images = torch.randn(1, 3, 65, 97)
        for cls in SEGMENTATION_MODELS:
            with self.subTest(model=cls.__name__):
                model = cls().eval()
                outputs = model(images)
                self.assertEqual(outputs.shape, (1, 2, 65, 97))
                (pred,) = model.postprocess(outputs)
                self.assertIsNone(pred.scores)
                torch.testing.assert_close(pred.mask, outputs[0].argmax(0))
