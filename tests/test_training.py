"""Test tensor-batch training, evaluation and model selection."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from src.common.types import ClsMtrcs, DetPred, DetTgt, SSegMtrcs
from src.training import SegLoss, det_metrics, evaluate, fit, load_checkpoint


class TrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cpu")
        self.logits = torch.tensor([[2., 0.], [1., 0.], [0., 3.]])
        self.labels = torch.tensor([0, 0, 1])
        self.loader = list(zip(self.logits.split(2), self.labels.split(2), strict=True))
        self.criterion = nn.CrossEntropyLoss(weight=torch.tensor([1., 4.]))

    def test_classification_uses_dataset_scores_and_sample_weighted_loss(self) -> None:
        result = evaluate(nn.Identity(), iter(self.loader), self.device, self.criterion)
        batch_sum = sum(len(x) * self.criterion(x, y).item() for x, y in self.loader)
        assert result.loss is not None
        self.assertAlmostEqual(result.loss, batch_sum / 3)
        self.assertEqual((result.num_samples, result.num_batches), (3, 2))
        self.assertEqual(result.metrics, ClsMtrcs(1., 1., 1., 1., 1., [[2, 0], [0, 1]]))

    def test_failure_restores_frozen_modules(self) -> None:
        model = nn.Sequential(nn.Identity(), nn.Dropout())
        model[1].eval()
        with self.assertRaises(ValueError):
            evaluate(model, [*self.loader, (self.logits, self.labels[:, None])], self.device)
        self.assertEqual([m.training for m in model.modules()], [True, True, False])

    def test_fit_stops_on_exact_tie(self) -> None:
        model = nn.Linear(2, 2)
        with TemporaryDirectory() as directory:
            history = fit(
                model, self.loader, self.loader, epochs=4, device=self.device, patience=1,
                optimizer=torch.optim.SGD(model.parameters(), lr=0), criterion=self.criterion,
                output_dir=directory,
            )
            self.assertEqual([train.epoch for train, _ in history], [1, 2])
            for name in ("best.pt", "last.pt"):
                restored = nn.Linear(2, 2)
                load_checkpoint(restored, Path(directory) / name, self.device)
                torch.testing.assert_close(restored(self.logits), model(self.logits))

    def test_segmentation_accumulates_valid_pixels(self) -> None:
        logits = torch.tensor([[[[1., 0., 1., 0.]], [[0., 1., 0., 1.]]]])
        loader = [(logits, torch.tensor([[[0, 1, 1, 255]]]))] * 2
        result = evaluate(nn.Identity(), loader, self.device, ignore_index=255)
        self.assertIsNone(result.loss)
        assert isinstance(result.metrics, SSegMtrcs)
        self.assertEqual(result.metrics.foreground_iou, 0.5)
        self.assertEqual(result.metrics.confusion_matrix, [[2, 0], [2, 2]])

    def test_segmentation_fit_and_scheduler(self) -> None:
        model = nn.Conv2d(1, 2, 1)
        loader = [(torch.ones(1, 1, 2, 2), torch.tensor([[[0, 1], [1, -100]]]))]
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.5)
        with TemporaryDirectory() as directory:
            history = fit(model, loader, loader, optimizer, SegLoss.CrossEntropy(), self.device,
                          epochs=2, scheduler=scheduler, output_dir=directory)
        self.assertEqual([train.lr for train, _ in history], [0.1, 0.05])
        self.assertIsInstance(history[-1][1].metrics, SSegMtrcs)

    def test_detection_matches_per_image(self) -> None:
        boxes = torch.tensor([[0., 0., 2., 2.]])
        labels = torch.tensor([1])
        result = det_metrics([DetPred(labels, boxes, torch.tensor([0.9]))], [DetTgt(labels, boxes)])
        self.assertAlmostEqual(result.map50_95, 1.)

    def test_ignored_pixels_have_zero_loss_and_gradient(self) -> None:
        for loss in (SegLoss.CrossEntropy(), SegLoss.Focal(), SegLoss.Dice(), SegLoss.IoU(),
                     SegLoss.Tversky(), SegLoss.FocalTversky(gamma=0.5)):
            with self.subTest(loss=loss.get_name()):
                logits = torch.randn(1, 2, 2, 2, requires_grad=True)
                value = loss(logits, torch.full((1, 2, 2), -100))
                value.backward()
                self.assertEqual(value.item(), 0)
                torch.testing.assert_close(logits.grad, torch.zeros_like(logits))
