"""Exercise the YAML builder without relying on the local OneDrive dataset."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from PIL import Image
from torchvision.transforms import v2

from src.common.csv import read_csv
from src.common.json import read_json, write_json
from src.common.yaml import load_yaml_file, save_yaml_file
from src.data.builder import build_dataset, load_dataset_config
from src.data.dataset import ClsDataset, DetDataset, KeypointDataset, SegDataset, build_loaders
from src.data.split import save_split_csv, split_indices, split_segmentation_dataset


class BuilderTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.yaml = self.root / "task.yaml"
        self.config = {
            "name": "示例", "root": ".", "images": "images", "annotations": "labels",
            "task": "cls", "classes": {0: "No", 1: "Yes"}, "ignore": ["Unknown"],
        }
        save_yaml_file(self.yaml, self.config)

    def pair(self, stem, **annotation):
        image = self.root / "images" / (stem + ".png")
        label = self.root / "labels" / (stem + ".json")
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 6)).save(image)
        write_json(label, {"imageHeight": 6, "imageWidth": 8, **annotation})

    def test_limit_counts_valid_samples_and_stops_early(self):
        self.assertEqual(load_yaml_file(self.yaml), self.config)
        self.pair("a", flags={"Unknown": True})
        for stem in "bcd":
            self.pair(stem, flags={"Yes": True})
        # Seed 0 visits c, a, b, d. The fourth JSON should never be read.
        with patch("src.data.builder.read_json", wraps=read_json) as read, patch("PIL.Image.open") as decode:
            dataset = build_dataset(self.yaml, max_samples=2, seed=0)
            self.assertEqual(read.call_count, 3)
            self.assertEqual(dataset.sample_ids, ("c", "b"))
            self.assertEqual(dataset.subset([1, 0]).sample_ids, ("b", "c"))
            decode.assert_not_called()
        self.assertEqual(build_dataset(self.yaml, max_samples=2, seed=0).sample_ids, dataset.sample_ids)
        self.assertEqual(len(build_dataset(self.yaml)), 3)
        self.assertEqual(len(build_dataset(self.yaml, max_samples=20)), 3)
        for limit in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                build_dataset(self.yaml, max_samples=limit)

    def test_relative_pairing_and_subset(self):
        self.pair("a/img", flags={"No": True})
        self.pair("b/img", flags={"Yes": True})
        self.pair("img", flags={"No": True})
        save_yaml_file(self.yaml, dict(self.config, use_subdirs=True))
        dataset = build_dataset(load_dataset_config(self.yaml))
        self.assertIsInstance(dataset, ClsDataset)
        subset = dataset.subset([1, 0])
        self.assertEqual(subset.labels, [1, 0])
        self.assertEqual(subset.image_paths, ("images/b/img.png", "images/a/img.png"))
        self.assertEqual(subset.annotation_paths, ("labels/b/img.json", "labels/a/img.json"))
        save_yaml_file(self.yaml, dict(self.config, use_subdirs=True, subdirs=["a"]))
        self.assertEqual(build_dataset(self.yaml).sample_ids, ("a/img",))

    def test_conflict_reports_path(self):
        self.pair("bad", flags={"No": True, "Yes": True})
        with self.assertRaisesRegex(ValueError, "bad.json"):
            build_dataset(self.yaml)

    def test_classification_manifest_preserves_labels_and_order(self) -> None:
        for name in ("a", "b", "c", "d"):
            self.pair(name, flags={"Yes" if name in "bd" else "No": True})
        dataset = build_dataset(self.yaml)
        parts = dataset.subsets(([3, 0], [2], [1]))
        path = self.root / "split.csv"
        save_split_csv(parts, path)
        rows = list(read_csv(path))
        self.assertEqual([row["split"] for row in rows], ["train", "train", "val", "test"])
        self.assertEqual([row["image"] for row in rows], [f"images/{x}.png" for x in "dacb"])
        self.assertEqual([row["annotation"] for row in rows], [f"labels/{x}.json" for x in "dacb"])
        self.assertEqual([row["label"] for row in rows], ["1", "0", "0", "1"])

    def test_segmentation_split_and_manifest_are_lazy(self) -> None:
        polygon = {"label": "Yes", "points": [[0, 0], [7, 0], [0, 5]]}
        for i in range(40):
            self.pair(f"{i:02}", shapes=[polygon] if i % 2 else [])
        for skip_empty in (True, False):
            with self.subTest(skip_empty=skip_empty):
                save_yaml_file(self.yaml, dict(
                    self.config, task="seg", label_source="shapes", skip_empty=skip_empty,
                ))
                dataset = build_dataset(self.yaml)
                labels = [int(stem) % 2 for stem in dataset.sample_ids]
                ratios = (0.6, 0.2, 0.2)
                expected = split_indices(len(dataset), labels=labels, seed=31, ratios=ratios)
                path = self.root / "split.csv"
                with patch("PIL.Image.open") as decode, patch("src.data.labelme._rasterize") as rasterize:
                    parts = split_segmentation_dataset(dataset, ratios=ratios, seed=31)
                    save_split_csv(parts, path)
                    decode.assert_not_called()
                    rasterize.assert_not_called()
                rows = list(read_csv(path))
                self.assertEqual(list(rows[0]), ["split", "image", "annotation"])
                self.assertEqual(len(rows), len(dataset))
                for name, indices in zip(("train", "val", "test"), expected, strict=True):
                    images = [row["image"] for row in rows if row["split"] == name]
                    self.assertEqual(images, [dataset.image_paths[i] for i in indices])

    def test_missing_annotation_reports_path(self):
        self.pair("missing", flags={"Yes": True})
        (self.root / "labels" / "missing.json").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "missing.json"):
            build_dataset(self.yaml)

    def test_segmentation_foreground_aliases(self):
        save_yaml_file(self.yaml, dict(
            self.config, task="seg", label_source="shapes", positive_labels=["Deposition"],
        ))
        for i, name in enumerate(("Yes", "Deposition")):
            self.pair(str(i), shapes=[{"label": name, "points": [[0, 0], [7, 0], [0, 5]]}])
        dataset = build_dataset(self.yaml)
        torch.testing.assert_close(dataset[0][1]["labels"], dataset[1][1]["labels"])

    def test_shapes_need_verified_negatives(self):
        save_yaml_file(self.yaml, dict(
            self.config, label_source="shapes", positive_labels=["object"],
            negative_policy="verified_only", skip_empty=True,
        ))
        self.pair("a", shapes=[])
        self.pair("b", shapes=[], flags={"No": True})
        self.pair("c", shapes=[{"label": "object", "points": [[1, 1], [5, 1], [2, 4]]}])
        dataset = build_dataset(self.yaml)
        self.assertIsInstance(dataset, ClsDataset)
        self.assertEqual(dataset.labels, [0, 1])

    def test_segmentation_ignored_pixels_win_overlap(self):
        save_yaml_file(self.yaml, dict(self.config, task="seg", label_source="shapes", skip_empty=True))
        ignored = {"label": "Unknown", "points": [[1, 1], [3, 1], [1, 3]]}
        foreground = {"label": "Yes", "points": [[0, 0], [7, 0], [0, 5]]}
        self.pair("a", shapes=[ignored])
        self.pair("b", shapes=[ignored, foreground])
        dataset = build_dataset(self.yaml)
        self.assertIsInstance(dataset, SegDataset)
        self.assertEqual(dataset.sample_ids, ("b",))
        mask = dataset.subset([0])[0][1]["labels"]
        self.assertEqual([mask[1, 1].item(), mask[0, 0].item(), mask[5, 7].item()], [-100, 1, 0])
        parts = dict.fromkeys(("train", "val", "test"), dataset)
        _, val, _ = build_loaders(parts, batch_size=1, size=(12, 16))
        resized = next(iter(val))[1]["labels"][0]
        self.assertTrue(torch.equal(resized, mask.repeat_interleave(2, 0).repeat_interleave(2, 1)))

    def test_loader_preprocessing_is_shared_and_leaves_original_intact(self):
        self.pair("a", flags={"Yes": True})
        dataset = build_dataset(self.yaml)
        parts = dict.fromkeys(("train", "val", "test"), dataset)
        loaders = build_loaders(parts, batch_size=1, size=4, mean=(0.5,) * 3, std=(0.25,) * 3)
        for loader in loaders:
            images, targets = next(iter(loader))
            torch.testing.assert_close(images, torch.full((1, 3, 4, 4), -2.0))
            self.assertEqual(targets["labels"].item(), 1)
        original, _ = dataset[0]
        torch.testing.assert_close(original, torch.zeros(3, 6, 8))
        _, val, _ = build_loaders(parts, batch_size=1, size=4)
        torch.testing.assert_close(next(iter(val))[0], torch.zeros(1, 3, 4, 4))
        with self.assertRaisesRegex(ValueError, "mean and std"):
            build_loaders(parts, batch_size=1, mean=(0.5,) * 3)

    def test_detection_and_keypoint_resize(self):
        save_yaml_file(self.yaml, dict(self.config, task="det", label_source="shapes"))
        self.pair("a", shapes=[{"label": "Yes", "shape_type": "rectangle", "points": [[4, 5], [1, 2]]}])
        boxes = build_dataset(self.yaml)
        self.assertIsInstance(boxes, DetDataset)
        parts = dict.fromkeys(("train", "val", "test"), boxes)
        _, val, _ = build_loaders(parts, batch_size=1, size=(12, 16))
        self.assertEqual(next(iter(val))[1]["boxes"][0].tolist(), [[2, 4, 8, 10]])
        save_yaml_file(self.yaml, dict(self.config, task="keypoint", label_source="shapes", required_flag="ok"))
        self.pair("a", shapes=[])
        self.pair("b", flags={"ok": True}, shapes=[{"label": "Yes", "shape_type": "point", "points": [[1, 2]]}])
        points = build_dataset(self.yaml)
        self.assertIsInstance(points, KeypointDataset)
        self.assertEqual(points.sample_ids, ("b",))
        parts = dict.fromkeys(("train", "val", "test"), points)
        train, val, test = build_loaders(
            parts, batch_size=1, size=(12, 16), train_transform=v2.RandomHorizontalFlip(p=1),
        )
        self.assertEqual(next(iter(train))[1]["points"][0].tolist(), [[14, 4]])
        for loader in (val, test):
            self.assertEqual(next(iter(loader))[1]["points"][0].tolist(), [[2, 4]])
        self.assertEqual(points[0][1]["points"].tolist(), [[1, 2]])
