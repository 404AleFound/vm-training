"""Test tensor-batch training, evaluation and model selection."""

import unittest
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from src.algorithm.resnet18 import ResNet18
from src.common.types import ClsMtrcs, ClsTgt, DetPred, DetTgt, SSegMtrcs, SSegPred, SSegTgt
from src.training import ClsMetrics, DetMetrics, SegLoss, SSegMetrics, eval_one_epoch, fit


class Classifier(nn.Sequential):
    postprocess = ResNet18.postprocess


class Segmenter(nn.Sequential):
    num_classes = 2

    def postprocess(self, outputs: torch.Tensor) -> list[SSegPred]:
        return [SSegPred(mask) for mask in outputs.argmax(1)]


class TrainingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cpu")
        self.logits = torch.tensor([[2., 0.], [1., 0.], [0., 3.]])
        self.labels = torch.tensor([0, 0, 1])
        self.loader = list(zip(self.logits.split(2), self.labels.split(2), strict=True))
        self.criterion = nn.CrossEntropyLoss(weight=torch.tensor([1., 4.]))

    def test_classification_uses_dataset_scores_and_sample_weighted_loss(self) -> None:
        result = eval_one_epoch(Classifier(), iter(self.loader), self.criterion, self.device, metric_cls=ClsMetrics)
        batch_sum = sum(len(x) * self.criterion(x, y).item() for x, y in self.loader)
        assert result.loss is not None
        self.assertAlmostEqual(result.loss, batch_sum / 3)
        self.assertEqual((result.num_samples, result.num_batches), (3, 2))
        self.assertEqual(result.metrics, ClsMtrcs(1., 1., 1., 1., 1., [[2, 0], [0, 1]]))

    def test_empty_validation_loader(self) -> None:
        with self.assertRaisesRegex(ValueError, "Empty evaluation loader"):
            eval_one_epoch(Classifier(), [], self.criterion, self.device, metric_cls=ClsMetrics)

    def test_fit_stops_on_exact_tie(self) -> None:
        model = Classifier(nn.Linear(2, 2))
        with TemporaryDirectory() as directory:
            history = fit(
                model, self.loader, self.loader, epochs=4, device=self.device, patience=1,
                optimizer=torch.optim.SGD(model.parameters(), lr=0), monitor="macro_f1",
                output_dir=Path(directory), criterion=self.criterion, metric_cls=ClsMetrics,
            )
            self.assertEqual([train.epoch for train, _ in history], [1, 2])
            for name in ("best.pt", "last.pt"):
                restored = Classifier(nn.Linear(2, 2))
                restored.load_state_dict(torch.load(Path(directory) / name, weights_only=True))
                torch.testing.assert_close(restored(self.logits), model(self.logits))

    def test_lower_loss_does_not_break_score_tie(self) -> None:
        layer = nn.Linear(2, 2, bias=False)
        nn.init.eye_(layer.weight)
        model = Classifier(layer)
        with TemporaryDirectory() as directory:
            history = fit(
                model, self.loader, self.loader, torch.optim.SGD(model.parameters(), lr=0.1),
                self.criterion, self.device, epochs=4, patience=1, output_dir=Path(directory),
                monitor="macro_f1", metric_cls=ClsMetrics,
            )
            self.assertEqual(len(history), 2)
            first, second = history[0][1], history[1][1]
            self.assertEqual(first.metrics, second.metrics)
            assert first.loss is not None and second.loss is not None
            self.assertLess(second.loss, first.loss)
            best = torch.load(Path(directory) / "best.pt", weights_only=True)
            self.assertFalse(torch.equal(best["0.weight"], layer.weight))

    def test_segmentation_accumulates_valid_pixels(self) -> None:
        logits = torch.tensor([[[[1., 0., 1., 0.]], [[0., 1., 0., 1.]]]])
        loader = [(logits, torch.tensor([[[0, 1, 1, 255]]]))] * 2
        result = eval_one_epoch(
            Segmenter(nn.Identity()), loader, SegLoss.CrossEntropy(ignore_index=255), self.device,
            metric_cls=partial(SSegMetrics, 2, 255),
        )
        self.assertIsNotNone(result.loss)
        assert isinstance(result.metrics, SSegMtrcs)
        self.assertEqual(result.metrics.foreground_iou, 0.5)
        self.assertEqual(result.metrics.confusion_matrix, [[2, 0], [2, 2]])

    def test_segmentation_fit_and_scheduler(self) -> None:
        model = Segmenter(nn.Conv2d(1, 2, 1))
        loader = [(torch.ones(1, 1, 2, 2), torch.tensor([[[0, 1], [1, -100]]]))]
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.5)
        with TemporaryDirectory() as directory:
            history = fit(model, loader, loader, optimizer, SegLoss.CrossEntropy(), self.device, monitor="foreground_iou",
                          epochs=2, scheduler=scheduler, output_dir=Path(directory), metric_cls=partial(SSegMetrics, 2))
        self.assertEqual([train.lr for train, _ in history], [0.1, 0.05])
        for _, val in history:
            assert isinstance(val.metrics, SSegMtrcs)
            self.assertEqual(sum(map(sum, val.metrics.confusion_matrix)), 3)

    def test_detection_matches_per_image(self) -> None:
        boxes = torch.tensor([[0., 0., 2., 2.]])
        labels = torch.tensor([1])
        pred = DetPred(labels, boxes, torch.tensor([0.9]))
        metrics = DetMetrics()
        metrics.update([pred], [DetTgt(labels, boxes)])
        result = metrics.compute()
        self.assertAlmostEqual(result.map50_95, 1.)

    def test_multiclass_auc_uses_all_scores(self) -> None:
        loader = [(torch.eye(3), torch.arange(3))]
        result = eval_one_epoch(Classifier(), loader, nn.CrossEntropyLoss(), self.device, metric_cls=ClsMetrics)
        assert isinstance(result.metrics, ClsMtrcs)
        self.assertEqual(result.metrics.roc_auc, 1.0)

    def test_segmentation_keeps_absent_classes(self) -> None:
        model = Segmenter()
        model.num_classes = 3
        loader = [(torch.zeros(1, 3, 2, 2), torch.zeros(1, 2, 2, dtype=torch.long))]
        result = eval_one_epoch(model, loader, SegLoss.CrossEntropy(), self.device, metric_cls=partial(SSegMetrics, 3))
        assert isinstance(result.metrics, SSegMtrcs)
        self.assertEqual(result.metrics.confusion_matrix, [[4, 0, 0], [0, 0, 0], [0, 0, 0]])

    def test_typed_targets(self) -> None:
        cls = ClsMetrics()
        cls.update(Classifier().postprocess(self.logits), [ClsTgt(y) for y in self.labels])
        self.assertEqual(cls.compute().confusion_matrix, [[2, 0], [0, 1]])

        seg = SSegMetrics(2, ignore_index=255)
        seg.update([SSegPred(torch.tensor([[0, 1]]))], [SSegTgt(torch.tensor([[0, 255]]))])
        self.assertEqual(seg.compute().confusion_matrix, [[1, 0], [0, 0]])

    def test_ignored_pixels_have_zero_loss_and_gradient(self) -> None:
        for loss in (SegLoss.CrossEntropy(), SegLoss.Focal(), SegLoss.Dice(), SegLoss.IoU(),
                     SegLoss.Tversky(), SegLoss.FocalTversky(gamma=0.5)):
            with self.subTest(loss=loss.get_name()):
                logits = torch.randn(1, 2, 2, 2, requires_grad=True)
                value = loss(logits, torch.full((1, 2, 2), -100))
                value.backward()
                self.assertEqual(value.item(), 0)
                torch.testing.assert_close(logits.grad, torch.zeros_like(logits))
