"""Protocol tests for the SSDD detection task (ViTDet-style detector)."""

import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from engine.cli_args import get_args_parser
from engine.config import apply_experiment_config, load_experiment_config
from models.vitdet import SimpleFPN, ViT, load_vitdet_checkpoint
from tasks.detection.data import (
    DetectionLSJTransform, SSDDDetectionDataset, detection_protocol_identity)
from tasks.detection.evaluate import (
    DetectionPrediction, evaluate_detection)
from tasks.detection.heads import DETECTION_HEAD_TO_CLASS
from tasks.registry import get_task, task_contract


_PROJECT = Path(__file__).resolve().parents[3]
SSDD_ROOT = str(next((path for path in (
    _PROJECT / "dataset" / "SSDD", Path("/home/xyd/project/dataset/SSDD"))
    if path.is_dir()), Path("/home/xyd/project/dataset/SSDD")))
CHECKPOINT = str(next((path for path in (
    _PROJECT / "tuning" / "refined_checkpoint-80.pth",
    Path("/home/xyd/project/refined_checkpoint-80.pth"))
    if path.is_file()), Path("/home/xyd/project/refined_checkpoint-80.pth")))


def _args(**overrides):
    values = dict(
        detection_train_ann=os.path.join(SSDD_ROOT, "annotations", "train.json"),
        detection_val_ann=os.path.join(SSDD_ROOT, "annotations", "test.json"),
        detection_img_dir=os.path.join(SSDD_ROOT, "images"),
        detection_category_ids=[0],
        detection_head="vitdet_fasterrcnn",
        detection_head_params={
            "head_box_score_thresh": 0.05,
            "head_detections_per_img": 100,
            "rpn_nms_thresh": 0.7,
            "box_nms_thresh": 0.5,
        },
        nb_classes=2,
        dataset_name="SSDD",
        seed=2,
        research_validation_source="test",
        det_min_size=224,
        det_max_size=320,
        det_patch_size=16,
        det_window_size=14,
        drop_path=0.1,
        finetune=CHECKPOINT,
        batch_size=2,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _target(boxes, labels, ignore=None):
    n = len(boxes)
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32),
        "labels": torch.tensor(labels, dtype=torch.int64),
        "ignore": (torch.zeros(n, dtype=torch.bool)
                   if ignore is None else torch.tensor(ignore, dtype=torch.bool)),
    }


class SSDDDatasetTest(unittest.TestCase):
    def test_ssdd_dataset_loads_and_maps_categories(self):
        train = SSDDDetectionDataset(_args(), "train", is_train=False)
        self.assertEqual(len(train), 928)
        image, target = train[0]
        self.assertEqual(image.ndim, 3)
        self.assertEqual(image.shape[0], 3)
        self.assertGreaterEqual(float(image.min()), 0.0)
        self.assertLessEqual(float(image.max()), 1.0)
        for key in ("boxes", "labels", "area", "iscrowd", "ignore",
                    "image_id"):
            self.assertIn(key, target)
        self.assertEqual(target["labels"].unique().tolist(), [1])
        boxes = target["boxes"]
        self.assertTrue(bool((boxes[:, 2] > boxes[:, 0]).all()))
        self.assertTrue(bool((boxes[:, 3] > boxes[:, 1]).all()))
        height, width = image.shape[1:]
        self.assertTrue(bool((boxes[:, 2] <= width).all()))
        self.assertTrue(bool((boxes[:, 3] <= height).all()))

    def test_val_split_reads_test_json(self):
        val = SSDDDetectionDataset(_args(), "test", is_train=False)
        self.assertEqual(len(val), 232)

    def test_train_percent_samples_deterministically(self):
        args = _args(detection_train_percent=0.1)
        sampled_a = SSDDDetectionDataset(args, "train", is_train=False)
        sampled_b = SSDDDetectionDataset(args, "train", is_train=False)
        self.assertEqual(len(sampled_a), 93)  # round(928 * 0.1)
        self.assertEqual(
            sorted(sampled_a.images),
            sorted(sampled_b.images))
        # Every kept image still carries its annotations (whole-image sampling).
        image, target = sampled_a[0]
        self.assertGreater(len(target["boxes"]), 0)
        # The validation split is never subsampled.
        val = SSDDDetectionDataset(args, "test", is_train=False)
        self.assertEqual(len(val), 232)
        self.assertIn("train_percent", detection_protocol_identity(args))
        self.assertEqual(
            detection_protocol_identity(args)["train_percent"], 0.1)


class DetectionLSJTransformTest(unittest.TestCase):
    """LSJ training transform: output contract, alignment, determinism."""

    def _sample(self):
        import random
        from PIL import Image

        random.seed(2)
        image = Image.new("RGB", (700, 500), (10, 20, 30))
        boxes = torch.tensor(
            [[50., 60., 200., 250.],     # fully inside
             [650., 100., 700., 150.]],  # right edge: flip/crop may drop it
            dtype=torch.float32)
        masks = torch.zeros((2, 500, 700), dtype=torch.uint8)
        for idx, (x1, y1, x2, y2) in enumerate(boxes.tolist()):
            masks[idx, int(y1):int(y2), int(x1):int(x2)] = 1
        target = {
            "boxes": boxes,
            "labels": torch.tensor([1, 1], dtype=torch.int64),
            "area": torch.tensor([15000.0, 2500.0]),
            "iscrowd": torch.tensor([False, False]),
            "ignore": torch.tensor([False, False]),
            "masks": masks,
            "image_id": 7,
        }
        return image, target

    def test_lsj_output_contract_and_bounds(self):
        import random
        random.seed(2)
        transform = DetectionLSJTransform(pad_size=320)
        for _ in range(50):
            out_image, out_target = transform(*self._sample())
            self.assertEqual(tuple(out_image.shape), (3, 320, 320))
            self.assertGreaterEqual(float(out_image.min()), 0.0)
            self.assertLessEqual(float(out_image.max()), 1.0)
            boxes = out_target["boxes"]
            self.assertTrue(bool((boxes[:, 2] > boxes[:, 0]).all()))
            self.assertTrue(bool((boxes[:, 3] > boxes[:, 1]).all()))
            self.assertTrue(bool((boxes[:, 2] <= 320).all()))
            self.assertTrue(bool((boxes[:, 3] <= 320).all()))
            n = boxes.shape[0]
            self.assertEqual(out_target["labels"].shape[0], n)
            self.assertEqual(out_target["area"].shape[0], n)
            self.assertEqual(out_target["masks"].shape[0], n)
            self.assertEqual(tuple(out_target["masks"].shape[1:]), (320, 320))
            self.assertEqual(out_target["image_id"], 7)

    def test_lsj_deterministic_under_seed(self):
        import random
        random.seed(2)
        first = DetectionLSJTransform(pad_size=320)(*self._sample())
        random.seed(2)
        second = DetectionLSJTransform(pad_size=320)(*self._sample())
        self.assertTrue(torch.equal(first[0], second[0]))
        for key in ("boxes", "labels", "area", "iscrowd", "ignore", "masks"):
            self.assertTrue(
                torch.equal(first[1][key], second[1][key]),
                f"target[{key}] differs between seeded draws")

    def test_lsj_empty_target_does_not_crash(self):
        import random
        random.seed(2)
        image, _ = self._sample()
        empty = {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros(0, dtype=torch.int64),
            "area": torch.zeros(0, dtype=torch.float32),
            "iscrowd": torch.zeros(0, dtype=torch.bool),
            "ignore": torch.zeros(0, dtype=torch.bool),
            "masks": torch.zeros((0, 500, 700), dtype=torch.uint8),
            "image_id": 7,
        }
        out_image, out_target = DetectionLSJTransform(pad_size=320)(
            image, empty)
        self.assertEqual(tuple(out_image.shape), (3, 320, 320))
        self.assertEqual(out_target["boxes"].shape[0], 0)
        self.assertEqual(tuple(out_target["masks"].shape), (0, 320, 320))


class DetectionEvaluatorTest(unittest.TestCase):
    def test_map_exact_match_is_one(self):
        predictions = {1: DetectionPrediction(
            torch.tensor([[10., 10., 30., 30.]]),
            torch.tensor([0.9]), torch.tensor([1]))}
        targets = {1: _target([[10, 10, 30, 30]], [1])}
        result = evaluate_detection(predictions, targets)
        self.assertAlmostEqual(result["mAP"], 1.0)
        self.assertAlmostEqual(result["mAP50"], 1.0)
        for threshold in ("0.80", "0.85", "0.90", "0.95"):
            self.assertAlmostEqual(result["bbox_ap_by_iou"][threshold], 1.0)

    def test_map_no_overlap_is_zero(self):
        predictions = {1: DetectionPrediction(
            torch.tensor([[0., 0., 10., 10.]]),
            torch.tensor([0.9]), torch.tensor([1]))}
        targets = {1: _target([[100, 100, 110, 110]], [1])}
        result = evaluate_detection(predictions, targets)
        self.assertAlmostEqual(result["mAP"], 0.0)

    def test_map_iou_boundary_counts_one_threshold(self):
        # Boxes overlap with IoU exactly 0.5: TP at t=0.5, FP at t>=0.55.
        predictions = {1: DetectionPrediction(
            torch.tensor([[10., 10., 30., 30.]]),
            torch.tensor([0.9]), torch.tensor([1]))}
        targets = {1: _target([[10, 10, 30, 20]], [1])}
        result = evaluate_detection(predictions, targets)
        self.assertAlmostEqual(result["mAP50"], 1.0)
        self.assertAlmostEqual(result["mAP"], 0.1, places=6)
        self.assertAlmostEqual(result["bbox_ap_by_iou"]["0.80"], 0.0)

    def test_map_ignore_semantics(self):
        # A detection matched to an ignored GT is neither TP nor FP.
        # pycocotools (the evaluation backend, as in mmdet) defines the AP of
        # an all-ignored-GT image as 1.0 (no TP/FP counted).
        predictions = {1: DetectionPrediction(
            torch.tensor([[10., 10., 30., 30.]]),
            torch.tensor([0.9]), torch.tensor([1]))}
        targets = {1: _target([[10, 10, 30, 30]], [1], ignore=[True])}
        result = evaluate_detection(predictions, targets)
        self.assertEqual(result["num_gt"], 0)
        self.assertAlmostEqual(result["mAP"], 1.0)


class ViTDetBackboneTest(unittest.TestCase):
    def test_checkpoint_loads_with_only_rel_pos_missing(self):
        vit = ViT(img_size=224, patch_size=16, embed_dim=768, depth=12,
                  num_heads=12, drop_path_rate=0.1, window_size=14)
        message = load_vitdet_checkpoint(vit, _args())
        missing = set(message.missing_keys)
        self.assertTrue(all("rel_pos" in key for key in missing))
        self.assertEqual(message.unexpected_keys, [])

    def test_forward_shapes_and_window_padding(self):
        vit = ViT(img_size=224, patch_size=16, embed_dim=768, depth=12,
                  num_heads=12, drop_path_rate=0.0, window_size=14)
        out = vit(torch.randn(1, 3, 224, 224))   # grid == window
        self.assertEqual(tuple(out.shape), (1, 768, 14, 14))
        out_small = vit(torch.randn(1, 3, 192, 192))  # grid < window
        self.assertEqual(tuple(out_small.shape), (1, 768, 12, 12))

    def test_simple_fpn_pyramid(self):
        neck = SimpleFPN(backbone_channel=768, in_channels=[192, 384, 768, 768],
                         out_channels=256, num_outs=5)
        levels = neck(torch.randn(1, 768, 14, 14))
        self.assertEqual(len(levels), 5)
        self.assertEqual(tuple(levels[0].shape), (1, 256, 56, 56))
        self.assertEqual(tuple(levels[4].shape), (1, 256, 4, 4))


class DetectorTest(unittest.TestCase):
    def test_detector_forward_backward_one_batch(self):
        model = DETECTION_HEAD_TO_CLASS["vitdet_fasterrcnn"].build_model(
            _args())
        model.train()
        images = [torch.randn(3, 320, 400), torch.randn(3, 260, 300)]
        targets = [
            {"boxes": torch.tensor([[50., 60., 200., 250.]], dtype=torch.float32),
             "labels": torch.tensor([1], dtype=torch.int64),
             "image_id": 1, "area": torch.tensor([15000.0]),
             "iscrowd": torch.tensor([False]), "ignore": torch.tensor([False]),
             "masks": torch.ones((1, 320, 400), dtype=torch.uint8)},
            {"boxes": torch.tensor([[20., 30., 120., 150.]], dtype=torch.float32),
             "labels": torch.tensor([1], dtype=torch.int64),
             "image_id": 2, "area": torch.tensor([10000.0]),
             "iscrowd": torch.tensor([False]), "ignore": torch.tensor([False]),
             "masks": torch.ones((1, 260, 300), dtype=torch.uint8)},
        ]
        loss_dict = model(images, targets)
        total = sum(loss for loss in loss_dict.values())
        self.assertTrue(torch.isfinite(total).item())
        total.backward()
        model.eval()
        with torch.no_grad():
            outputs = model(images)
        self.assertEqual(tuple(outputs[0]["boxes"].shape[1:]), (4,))


class DetectionProfileTest(unittest.TestCase):
    def test_profile_resolves_and_locks_protocol(self):
        config = load_experiment_config(
            "configs/experiments/sar_rsi_ssdd.yaml")
        self.assertEqual(config["task"]["plugin"], "object_detection")
        self.assertEqual(
            config["task"]["detection_head"]["id"], "vitdet_fasterrcnn")
        self.assertEqual(config["evaluation"]["primary_metric"], "bbox_mAP")
        args = get_args_parser().parse_args([])
        apply_experiment_config(args, config)
        self.assertEqual(args.task_plugin, "object_detection")
        self.assertEqual(args.detection_head, "vitdet_fasterrcnn")
        self.assertEqual(args.nb_classes, 2)
        self.assertEqual(args.det_min_size, 1024)
        self.assertEqual(args.primary_metric, "bbox_mAP")
        self.assertEqual(args.collaboration_mode, "always")
        self.assertEqual(args.collab_epochs, 12)
        self.assertEqual(args.collab_trials, 0)
        self.assertAlmostEqual(args.collab_distill_weight, 0.15)
        self.assertEqual(
            args.detection_head_params["head_box_score_thresh"], 0.05)
        identity = detection_protocol_identity(args)
        self.assertEqual(identity["task"], "object_detection")
        self.assertEqual(identity["num_classes"], 2)

    def test_detection_registers_feature_distillation_contract(self):
        task = get_task("object_detection")
        self.assertTrue(task.supports_distillation())
        self.assertEqual(
            set(task.distillation_adapters()),
            {"detection_fpn_feature_mse"})
        adapter = task_contract("object_detection")["distillation_adapters"][
            "detection_fpn_feature_mse"]
        self.assertEqual(
            adapter["normalization"],
            "mean_of_levelwise_channel_normalized_squared_l2")


if __name__ == "__main__":
    unittest.main()
