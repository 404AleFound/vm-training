"""Exercise the YAML builder without relying on the local OneDrive dataset."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import yaml
from PIL import Image
from torchvision.transforms import v2

from src.common.types import (
    BBox,
    ClsAnn,
    DetAnn,
    Img,
    KeypointAnn,
    Pt,
    Smpl,
    SmplPth,
    SSegAnn,
)
from src.common.utils import load_img, load_yaml
from src.data.builder import (
    discover_samples,
    load_ann,
    load_dataset_config,
    load_sample,
    load_samples,
)
from src.data.dataset import (
    ClsDataset,
    DetDataset,
    KeypointDataset,
    SSegDataset,
    build_loaders,
)
from src.data.split import split_dataset

_SPLITS: tuple[str, ...] = ("train", "val", "test")


class BuilderTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.yaml = self.root / "task.yaml"
        self.config = {
            "name": "示例", "root": ".", "images": "images", "annotations": "labels",
            "task": "cls", "classes": {0: "No", 1: "Yes"}, "ignore": ["Unknown"],
            "use_subdirs": False, "image_extensions": [".jpg", ".png"],
            "annotation_extension": ".json", "annotation_format": "labelme",
        }
        self.polygon = {"label": "Yes", "shape_type": "polygon", "points": [[0, 0], [7, 0], [0, 5]]}

    def configure(self, **overrides):
        data = {**self.config, **overrides}
        self.yaml.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
        return load_dataset_config(self.yaml)

    def pair(self, stem, **annotation):
        image = self.root / "images" / (stem + ".png")
        label = self.root / "labels" / (stem + ".json")
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 6)).save(image)
        data = {"imageHeight": 6, "imageWidth": 8, **annotation}
        label.write_text(json.dumps(data), encoding="utf-8")
        return SmplPth(stem, image, label)

    def samples(self, **overrides):
        config = self.configure(**overrides)
        return load_samples(discover_samples(config), config)

    def test_config_normalizes_root_classes_and_segmentation_task(self):
        config = self.configure(task="seg", label_source="shapes", classes={"0": "No", "1": "Yes"})
        self.assertEqual(load_yaml(self.yaml)["name"], "示例")
        self.assertEqual(config["root"], self.root)
        self.assertEqual(config["classes"], {0: "No", 1: "Yes"})
        self.assertEqual(config["task"], "sseg")

    def test_invalid_config(self):
        for fields in ({"classes": {1: "Yes"}}, {"classes": {0: "A", 1: "A"}}, {"task": "iseg"}):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "task.yaml"):
                self.configure(**fields)

    def test_filter_before_decode_and_sample_valid_entries_in_input_order(self):
        ignored = self.pair("a", flags={"Unknown": True})
        ignored.img_path.write_bytes(b"not an image")
        for stem in "bcd":
            self.pair(stem, flags={"Yes": True})
        config = self.configure(label_source="flags")
        self.assertIsNone(load_ann(ignored.anno_path, config))
        self.assertIsNone(load_sample(ignored, config))
        paths = discover_samples(config)
        samples = load_samples(paths[::-1], config)
        dataset = ClsDataset(samples)
        self.assertEqual(dataset.sample_ids, ("d", "c", "b"))
        for empty in ([], [ignored]):
            with self.assertRaises(ValueError):
                load_samples(empty, config)

    def test_load_samples_limits_decoding_and_repeats_with_same_seed(self):
        config = self.configure()
        paths = [self.pair(str(i), flags={"Yes": True}) for i in range(8)]
        with patch("src.data.builder.load_img", wraps=load_img) as decode:
            samples = load_samples(paths, config, max_samples=3, seed=42)
            self.assertEqual(decode.call_count, 3)
        again = load_samples(paths, config, max_samples=3, seed=42)
        self.assertEqual([s.id for s in samples], [s.id for s in again])
        self.assertEqual(len({s.id for s in samples}), 3)

    def test_load_samples_skips_filtered_entries_until_full(self):
        config = self.configure()
        paths = [self.pair(str(i), flags={"Unknown": True}) for i in range(4)]
        paths.extend(self.pair(stem, flags={"Yes": True}) for stem in ("a", "b"))
        samples = load_samples(paths, config, max_samples=2, seed=42)
        self.assertEqual({s.id for s in samples}, {"a", "b"})
        with self.assertRaises(ValueError):
            load_samples(paths, config, max_samples=0)

    def test_initialization_caches_decoded_image_and_target(self):
        path = self.pair("a", flags={"Yes": True})
        Image.new("RGB", (8, 6), "red").save(path.img_path)
        config = self.configure()
        sample = load_sample(path, config)
        assert isinstance(sample, Smpl)
        self.assertEqual(sample.id, "a")
        self.assertIsInstance(sample.img, Img)
        self.assertEqual(sample.anno, ClsAnn(1))
        dataset = ClsDataset([sample])
        path.img_path.unlink()
        path.anno_path.unlink()
        image, target = dataset.items[0]
        self.assertIs(image, sample.img)
        expected = torch.zeros((3, 6, 8), dtype=torch.uint8)
        expected[0] = 255
        torch.testing.assert_close(image.data, expected)
        torch.testing.assert_close(target.label, torch.tensor(1))
        self.assertIs(dataset[0][0], image)
        self.assertIs(dataset[0][1], target)

    def test_relative_pairing_and_subset(self):
        b = self.pair("b/img", flags={"Yes": True})
        a = self.pair("a/img", flags={"No": True})
        root = self.pair("img", flags={"No": True})
        self.assertEqual(discover_samples(self.configure()), [root])
        config = self.configure(use_subdirs=True)
        paths = discover_samples(config)
        self.assertEqual(paths, [a, b, root])
        dataset = ClsDataset(load_samples(paths, config))
        parts = split_dataset(dataset, ratios=(0.34, 0.33, 0.33), stratify=False)
        for part in parts.values():
            self.assertEqual(len(part), 1)
            self.assertIs(part.items[0], dataset.items[dataset.sample_ids.index(part.sample_ids[0])])
        self.assertEqual(discover_samples(self.configure(use_subdirs=True, subdirs=["a"])), [a])

    def test_duplicate_sample_id_is_rejected(self):
        path = self.pair("same", flags={"Yes": True})
        Image.new("RGB", (8, 6)).save(path.img_path.with_suffix(".jpg"))
        config = self.configure()
        with self.assertRaises(ValueError):
            discover_samples(config)

    def test_missing_annotation_reports_path(self):
        self.pair("missing", flags={"Yes": True}).anno_path.unlink()
        config = self.configure()
        with self.assertRaisesRegex(FileNotFoundError, r"missing\.json"):
            discover_samples(config)

    def test_conflict_reports_path(self):
        path = self.pair("bad", flags={"No": True, "Yes": True})
        config = self.configure(skip_empty=True)
        with self.assertRaisesRegex(ValueError, r"bad\.json"):
            load_samples([path], config)

    def test_annotation_size_must_match_image(self):
        path = self.pair("wrong_size", imageWidth=9, flags={"Yes": True})
        config = self.configure()
        with self.assertRaisesRegex(ValueError, "wrong_size"):
            load_sample(path, config)

    def test_invalid_shapes_are_not_filtered_as_empty(self):
        for task, shape_type, points in (
            ("det", "rectangle", [[1, 1], [1, 4]]),
            ("sseg", "polygon", [[0, 0], [1, 1]]),
            ("keypoint", "point", [[1, 1], [2, 2]]),
        ):
            with self.subTest(task=task):
                config = self.configure(task=task, label_source="shapes", skip_empty=True)
                path = self.pair("bad", shapes=[{"label": "Yes", "shape_type": shape_type, "points": points}])
                with self.assertRaisesRegex(ValueError, r"bad\.json"):
                    load_ann(path.anno_path, config)

    def test_stratified_split(self):
        img = Img(torch.zeros(3, 6, 8, dtype=torch.uint8))
        samples = [Smpl(str(i), img, ClsAnn(i % 2)) for i in range(40)]
        dataset = ClsDataset(samples)
        parts = split_dataset(dataset, max_samples=20, seed=31)
        again = split_dataset(dataset, max_samples=20, seed=31)
        self.assertEqual([len(part) for part in parts.values()], [16, 2, 2])
        self.assertEqual(len({sid for part in parts.values() for sid in part.sample_ids}), 20)
        for name, part in parts.items():
            self.assertEqual(part.sample_ids, again[name].sample_ids)
            self.assertEqual(sum(t.label.item() for _, t in part.items), len(part) // 2)
        for limit in (0, -1, 2):
            with self.assertRaises(ValueError):
                split_dataset(dataset, max_samples=limit)
        with self.assertRaises(ValueError):
            split_dataset(ClsDataset(samples + samples[:1]))

    def test_segmentation_split_uses_cached_masks(self):
        for i in range(40):
            self.pair(f"{i:02}", shapes=[self.polygon] if i % 2 else [])
        for skip_empty in (True, False):
            with self.subTest(skip_empty=skip_empty):
                dataset = SSegDataset(self.samples(task="seg", label_source="shapes", skip_empty=skip_empty))
                self.assertEqual(len(dataset), 20 if skip_empty else 40)
                parts = split_dataset(dataset, ratios=(0.6, 0.2, 0.2), seed=31)
                self.assertEqual(sum(map(len, parts.values())), len(dataset))
                for part in parts.values():
                    positives = sum(int(sid) % 2 for sid in part.sample_ids)
                    self.assertEqual(positives, len(part) if skip_empty else len(part) // 2)
                    for sid, item in zip(part.sample_ids, part.items, strict=True):
                        self.assertIs(item, dataset.items[dataset.sample_ids.index(sid)])

    def test_segmentation_foreground_aliases(self):
        for i, name in enumerate(("Yes", "Deposition")):
            self.pair(str(i), shapes=[dict(self.polygon, label=name)])
        dataset = SSegDataset(self.samples(task="seg", label_source="shapes", positive_labels=["Deposition"]))
        self.assertEqual(dataset[0][1].mask[0, 0].item(), 1)
        torch.testing.assert_close(dataset[0][1].mask, dataset[1][1].mask)

    def test_shapes_need_verified_negatives(self):
        self.pair("a", shapes=[])
        self.pair("b", shapes=[], flags={"No": True})
        self.pair("c", shapes=[dict(self.polygon, label="object")])
        dataset = ClsDataset(self.samples(
            label_source="shapes", positive_labels=["object"], negative_policy="verified_only", skip_empty=True,
        ))
        self.assertEqual(dataset.sample_ids, ("b", "c"))
        self.assertEqual([tgt.label.item() for _, tgt in dataset.items], [0, 1])

    def test_segmentation_ignored_pixels_win_overlap(self):
        ignored = dict(self.polygon, label="Unknown", points=[[1, 1], [3, 1], [1, 3]])
        self.pair("a", shapes=[ignored])
        self.pair("b", shapes=[ignored, self.polygon])
        samples = self.samples(task="seg", label_source="shapes", skip_empty=True)
        self.assertEqual([sample.id for sample in samples], ["b"])
        ann = samples[0].anno
        assert isinstance(ann, SSegAnn)
        self.assertEqual(list(ann.labels), [1])
        self.assertEqual(len(ann.ignored), 1)
        dataset = SSegDataset(samples)
        mask = dataset.items[0][1].mask
        self.assertEqual([mask[1, 1].item(), mask[0, 0].item(), mask[5, 7].item()], [-100, 1, 0])
        parts = dict.fromkeys(_SPLITS, dataset)
        _, val, _ = build_loaders(parts, batch_size=1, eval_transform=v2.Resize((12, 16), antialias=True))
        resized = next(iter(val))[1][0]
        torch.testing.assert_close(resized, mask.repeat_interleave(2, 0).repeat_interleave(2, 1))

    def test_loader_preprocessing_is_shared_and_leaves_original_intact(self):
        self.pair("a", flags={"Yes": True})
        dataset = ClsDataset(self.samples())
        parts = dict.fromkeys(_SPLITS, dataset)
        transform = v2.Compose([
            v2.Resize((4, 4), antialias=True), v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=(0.5,) * 3, std=(0.25,) * 3),
        ])
        loaders = build_loaders(parts, batch_size=1, train_transform=transform, eval_transform=transform)
        for loader in loaders:
            images, labels = next(iter(loader))
            torch.testing.assert_close(images, torch.full((1, 3, 4, 4), -2.0))
            torch.testing.assert_close(labels, torch.tensor([1]))
        self.assertIsNone(dataset.transform)
        torch.testing.assert_close(dataset[0][0].data, torch.zeros((3, 6, 8), dtype=torch.uint8))

    def test_detection_resize(self):
        self.pair("a", shapes=[{"label": "Yes", "shape_type": "rectangle", "points": [[4, 5], [1, 2]]}])
        samples = self.samples(task="det", label_source="shapes")
        ann = samples[0].anno
        assert isinstance(ann, DetAnn)
        self.assertEqual(list(ann.boxes), [BBox(Pt(1, 2), Pt(4, 5))])
        boxes = DetDataset(samples)
        parts = dict.fromkeys(_SPLITS, boxes)
        _, val, _ = build_loaders(parts, batch_size=1, eval_transform=v2.Resize((12, 16), antialias=True))
        target = next(iter(val))[1][0]
        self.assertEqual(target.labels.tolist(), [1])
        self.assertEqual(target.boxes.tolist(), [[2, 4, 8, 10]])
        self.assertEqual(boxes.items[0][1].boxes.tolist(), [[1, 2, 4, 5]])

    def test_keypoint_required_flag_resize_and_flip(self):
        point = {"label": "Yes", "shape_type": "point", "points": [[1, 2]]}
        self.pair("a", shapes=[point])
        self.pair("b", flags={"ok": True}, shapes=[point])
        samples = self.samples(task="keypoint", label_source="shapes", required_flag="ok", skip_empty=True)
        self.assertEqual([sample.id for sample in samples], ["b"])
        ann = samples[0].anno
        assert isinstance(ann, KeypointAnn)
        self.assertEqual(list(ann.points), [Pt(1, 2)])
        points = KeypointDataset(samples)
        self.assertEqual(points.items[0][1].labels.tolist(), [1])
        parts = dict.fromkeys(_SPLITS, points)
        resize = v2.Resize((12, 16), antialias=True)
        train, val, test = build_loaders(
            parts, batch_size=1,
            train_transform=v2.Compose([resize, v2.RandomHorizontalFlip(p=1)]),
            eval_transform=resize,
        )
        self.assertEqual(next(iter(train))[1][0].points.tolist(), [[14, 4]])
        for loader in (val, test):
            self.assertEqual(next(iter(loader))[1][0].points.tolist(), [[2, 4]])
        self.assertEqual(points[0][1].points.tolist(), [[1, 2]])
