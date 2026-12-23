"""Lightweight execution tests for the detection collaboration trainer."""

from collections import OrderedDict
import copy
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

import tasks.detection.strategies  # noqa: F401
from tasks.detection.distillation import DetectionFeatureDistillationTrainer


class _TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.conv = nn.Conv2d(3, 256, 1)

    def forward(self, images):
        feature = self.conv(images)
        return OrderedDict((
            ("0", feature),
            ("1", torch.nn.functional.avg_pool2d(feature, 2)),
        ))


class _TinyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = _TinyBackbone()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, images, targets=None):
        features = self.backbone(torch.stack(images))
        if self.training:
            return {"loss_box": features["0"].square().mean() * self.scale}
        return [{"boxes": torch.empty(0, 4), "scores": torch.empty(0),
                 "labels": torch.empty(0, dtype=torch.long)} for _ in images]


def _args():
    return SimpleNamespace(
        device="cpu", gpu=0, batch_size=1, accum_iter=1, amp=False,
        lr=1e-2, blr=1e-3, weight_decay=0.0, layer_decay=1.0,
        optimizer="adamw", adam_beta1=0.9, adam_beta2=0.999,
        optimization_strategy="standard_optimizer_cosine",
        loss_regularization_strategy="standard_detection",
        warmup_epochs=0, min_lr=0.0, epochs=1, clip_grad=1.0,
        collab_lr_scale=1.0, detection_category_ids=[0], nb_classes=2,
    )


class DetectionDistillationTrainerTest(unittest.TestCase):
    def test_frozen_teacher_student_update_and_checkpoint(self):
        args = _args()
        teacher, student = _TinyDetector(), _TinyDetector()
        teacher_args, student_args = copy.deepcopy(args), copy.deepcopy(args)
        candidate = {"method": "full", "args": {}, "params": {},
                     "checkpoint": "unused.pth"}
        def evaluation(value):
            return {"mAP": value, "mAP50": value, "mAP75": value}
        with (patch(
                "tasks.detection.distillation._build_model",
                side_effect=[(teacher, teacher_args), (student, student_args)]),
              patch(
                "tasks.detection.distillation.evaluate_det",
                side_effect=[evaluation(0.25), evaluation(0.10),
                             evaluation(0.25), evaluation(0.20),
                             evaluation(0.25), evaluation(0.20)])):
            trainer = DetectionFeatureDistillationTrainer(
                args, candidate, candidate, distill_weight=0.15)
            teacher_before = copy.deepcopy(teacher.state_dict())
            student_before = copy.deepcopy(student.state_dict())
            image = torch.randn(3, 8, 8)
            batch = ([image], [{"boxes": torch.empty(0, 4),
                                "labels": torch.empty(0, dtype=torch.long)}])
            result = trainer.train([batch], [batch], 1, eval_every=1)
            self.assertEqual(result["distillation_mode"], "fpn_feature_mse")
            self.assertGreater(result["distilled_units_last_epoch"], 0)
            for key, value in teacher.state_dict().items():
                torch.testing.assert_close(value, teacher_before[key])
            self.assertTrue(any(
                not torch.equal(value, student_before[key])
                for key, value in student.state_dict().items()))
            with tempfile.TemporaryDirectory() as temporary:
                checkpoint = Path(temporary) / "distilled.pth"
                trainer.save_challenger(str(checkpoint))
                payload = torch.load(
                    checkpoint, map_location="cpu", weights_only=False)
                self.assertEqual(
                    payload["adapter"]["id"],
                    "detection_fpn_feature_mse")
                restored = _TinyDetector()
                restored.load_state_dict(payload["model"], strict=True)


if __name__ == "__main__":
    unittest.main()
