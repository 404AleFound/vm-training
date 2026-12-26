import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from src.training import (
    ClsEvaluator,
    ClsMetric,
    SegEvaluator,
    SegLoss,
    SegMetric,
    cls_batch_step,
    evaluate,
    evaluate_classification,
    fit,
    load_checkpoint,
)


class TrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cpu")
        self.logits = torch.tensor([[2., 0.], [1., 0.], [0., 3.]])
        self.labels = torch.tensor([0, 0, 1])
        self.loader = [
            (x, {"labels": y[:, None]})
            for x, y in zip(self.logits.split(2), self.labels.split(2), strict=True)
        ]
        self.criterion = nn.CrossEntropyLoss(weight=torch.tensor([1., 4.]))
        self.metric = ClsMetric.Accuracy()

    def test_classification_preserves_order_and_loss_reductions(self) -> None:
        result = evaluate(
            nn.Identity(), self.loader, self.device, evaluator=ClsEvaluator(),
            metrics=[self.metric], criterion=self.criterion,
        )
        report = evaluate_classification(
            nn.Identity(), iter(self.loader), self.device, classes=["a", "b"],
            metrics=[self.metric], criterion=self.criterion,
        )
        batch_sum = sum(len(x) * self.criterion(x, y["labels"].flatten()).item() for x, y in self.loader)
        self.assertAlmostEqual(result.loss, batch_sum / 3)
        self.assertAlmostEqual(report.loss, self.criterion(self.logits, self.labels).item())
        self.assertEqual(result.metrics, report.metrics)
        self.assertEqual(report.metrics[self.metric.get_name()], 1.0)
        torch.testing.assert_close(report.targets, self.labels)
        torch.testing.assert_close(report.probabilities, self.logits.softmax(1))

    def test_failure_restores_frozen_modules_and_clears_predictions(self) -> None:
        model = nn.Sequential(nn.Identity(), nn.Dropout())
        model[1].eval()
        evaluator = ClsEvaluator()
        bad_loader = [(self.logits, {"labels": 1 - self.labels}), (self.logits, {})]
        with self.assertRaises(KeyError):
            evaluate(model, bad_loader, self.device, evaluator=evaluator, metrics=[self.metric])
        self.assertEqual([m.training for m in model.modules()], [True, True, False])
        evaluator.collect(evaluator.step(model, self.loader[1], self.device))
        self.assertEqual(evaluator.compute([self.metric])[self.metric.get_name()], 1.0)

    def test_fit_keeps_first_checkpoint_on_exact_tie(self) -> None:
        model = nn.Linear(2, 2)
        with TemporaryDirectory() as directory:
            result = fit(
                model, self.loader, self.loader, epochs=4, device=self.device, early_stop_patience=1,
                optimizer=torch.optim.SGD(model.parameters(), lr=0), criterion=self.criterion,
                batch_step=cls_batch_step, evaluator=ClsEvaluator(), metrics=[self.metric],
                monitor=self.metric.get_name(), run_dir=Path(directory),
            )
            self.assertEqual(result.best_epoch, 1)
            self.assertEqual(len(result.history), 2)
            restored = nn.Linear(2, 2)
            load_checkpoint(restored, result.best_checkpoint, self.device)
            torch.testing.assert_close(restored(self.logits), model(self.logits))

    def test_foreground_iou_and_confusion_matrix_survive_reset(self) -> None:
        logits = torch.tensor([[[[1., 0., 1., 0.]], [[0., 1., 0., 1.]]]])
        loader = [(logits, {"labels": torch.tensor([[[0, 1, 1, -100]]])})]
        metric = SegMetric.ForegroundIoU()
        evaluator = SegEvaluator(2)
        result = evaluate(nn.Identity(), loader, self.device, evaluator=evaluator, metrics=[metric])
        self.assertEqual(result.metrics[metric.get_name()], 0.5)
        torch.testing.assert_close(evaluator.last_confusion_matrix, torch.tensor([[1, 0], [1, 1]]))

    def test_ignored_pixels_have_zero_loss_and_gradient(self) -> None:
        for loss in (SegLoss.CrossEntropy(), SegLoss.Focal(), SegLoss.Dice(), SegLoss.IoU(),
                     SegLoss.Tversky(), SegLoss.FocalTversky(gamma=0.5)):
            with self.subTest(loss=loss.get_name()):
                logits = torch.randn(1, 2, 2, 2, requires_grad=True)
                value = loss(logits, torch.full((1, 2, 2), -100))
                value.backward()
                self.assertEqual(value.item(), 0)
                torch.testing.assert_close(logits.grad, torch.zeros_like(logits))
