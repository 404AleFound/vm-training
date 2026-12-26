"""Check transform selection using in-memory images and annotations."""

import unittest

import torch
from torchvision.transforms import v2

from src.data import augment
from src.data.dataset import ClsDataset, SegDataset, build_loaders


class TransformTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = torch.zeros(3, 32, 48, dtype=torch.uint8)
        self.image[:, 4:26, 3:22] = 255
        self.mask = self.image[0].gt(0).long()
        self.cls = ClsDataset([self.image], [{"labels": torch.tensor([1])}])
        self.seg = SegDataset([self.image], [{"mask": self.mask, "labels": torch.tensor([1])}])

    def test_presets_use_deterministic_evaluation_and_leave_sources_intact(self) -> None:
        for dataset, transform in (
            (self.cls, augment.classification_transform),
            (self.seg, augment.segmentation_transform),
        ):
            with self.subTest(transform=transform.__name__):
                parts = dict.fromkeys(("train", "val", "test"), dataset)
                train, val, test = build_loaders(parts, batch_size=1, transform=transform)
                self.assertIsInstance(train.dataset.transform, v2.Transform)
                self.assertIs(val.dataset.transform, test.dataset.transform)
                self.assertIsNot(train.dataset.transform, val.dataset.transform)
                before = torch.random.get_rng_state()
                image, target = val.dataset[0]
                torch.testing.assert_close(test.dataset[0], (image, target))
                self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
                self.assertEqual(image.shape, (3, augment.INPUT_SIZE, augment.INPUT_SIZE))
                self.assertEqual(image.dtype, torch.float32)
                self.assertEqual(dataset[0][0].shape, self.image.shape)
                if dataset is self.cls:
                    self.assertEqual(target["labels"].item(), 1)
                else:
                    self.assertEqual(target["labels"].shape, image.shape[-2:])

    def test_segmentation_geometry_stays_aligned(self) -> None:
        parts = dict.fromkeys(("train", "val", "test"), self.seg)
        train, _, _ = build_loaders(
            parts, batch_size=1, size=48, transform=augment.segmentation_transform,
        )
        with torch.random.fork_rng(devices=[]):
            for seed in range(8):
                torch.manual_seed(seed)
                image, target = train.dataset[0]
                mask = target["labels"]
                self.assertEqual(mask.dtype, torch.long)
                self.assertEqual(mask.shape, (48, 48))
                self.assertEqual(mask.unique().tolist(), [0, 1])
                # Interpolated image boundaries may differ from nearest-neighbor mask edges.
                bright = image.amax(0) > image.max() / 2
                self.assertGreater((bright == mask.bool()).float().mean().item(), 0.95)
        torch.testing.assert_close(self.seg[0][1]["labels"], self.mask)

    def test_preset_cannot_accidentally_apply_augmentation_twice(self) -> None:
        parts = dict.fromkeys(("train", "val", "test"), self.cls)
        with self.assertRaisesRegex(ValueError, "preset"):
            build_loaders(
                parts, batch_size=1, transform=augment.classification_transform,
                train_transform=v2.RandomHorizontalFlip(),
            )
