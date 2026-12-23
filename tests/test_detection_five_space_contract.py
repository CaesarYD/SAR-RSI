"""Contract tests for detection's first-class fifth strategy space."""

from types import SimpleNamespace
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch.nn as nn
import torch
import torch.nn.functional as F

from engine.memory import ResearchMemory
from engine.orchestrator import StrategySpec, apply_strategy_to_args
from engine.proposer import (
    CompositeProposalError,
    build_strategy_catalogue,
    validate_composite_proposal,
)
from tasks.detection.trainer import _sync_head_params
from tasks.detection.heads import DETECTION_HEAD_TO_CLASS
from engine.workflow import AutoResearchWorkflow, WorkflowError


def _section(component_name, fixed_parameters=None, tunable_parameters=None):
    return {
        "component_name": component_name,
        "fixed_parameters": fixed_parameters or [],
        "tunable_parameters": tunable_parameters or [],
        "hypothesis": f"Keep {component_name} controlled.",
        "rationale": "Isolate one causal mechanism per experiment.",
        "expected_strengths": ["auditable parameter ownership"],
        "risks": ["may not improve validation mAP"],
    }


def _manifest():
    return {
        "plugins": [],
        "task": {"plugin": "object_detection"},
        "research": {
            "hypothesis_id": "det-head-nms-v1",
            "family": "detection_head",
            "strategy_family": "vitdet_fasterrcnn_head",
            "strategy_mode": "new",
            "causal_variable": "RPN and box suppression thresholds",
            "expected_signature": "Improved validation mAP without unstable recall.",
            "falsifier": "The bounded head search does not improve validation mAP.",
            "diversity_hypothesis": "Proposal selection changes detector errors.",
            "collaboration_recommendation": "skip",
        },
        "peft": _section("full"),
        "augmentation": _section("ssdd_det"),
        "optimization": _section(
            "standard_optimizer_multistep",
            [{"name": "optimizer", "value": "adamw"}],
        ),
        "loss_regularization": _section("standard_detection"),
        "detection_head": _section(
            "vitdet_fasterrcnn",
            [
                {"name": "head_detections_per_img", "value": 100},
                {"name": "rpn_nms_thresh", "value": 0.7},
                {"name": "box_nms_thresh", "value": 0.5},
            ],
            [{
                "name": "head_box_score_thresh",
                "distribution": {"type": "float", "low": 0.01, "high": 0.25},
            }],
        ),
    }


class DetectionFiveSpaceContractTest(unittest.TestCase):
    def test_one_stage_heads_are_registered_with_conditional_parameters(self):
        expected = {
            "vitdet_retinanet": {
                "head_score_thresh", "head_nms_thresh",
                "head_detections_per_img", "head_topk_candidates",
            },
            "vitdet_fcos": {
                "head_score_thresh", "head_nms_thresh",
                "head_detections_per_img", "head_topk_candidates",
                "fcos_center_sampling_radius",
            },
            "vitdet_cascade_rcnn": {
                "head_box_score_thresh", "head_detections_per_img",
                "rpn_nms_thresh", "box_nms_thresh", "cascade_iou_stage1",
                "cascade_iou_stage2", "cascade_iou_stage3",
            },
            "vitdet_detr": {
                "detr_num_queries", "detr_score_thresh",
                "detr_detections_per_img", "detr_feature_size",
                "detr_encoder_layers", "detr_decoder_layers",
            },
        }
        for name, parameter_names in expected.items():
            head = DETECTION_HEAD_TO_CLASS[name]
            self.assertNotEqual(head.architecture_family, "unknown")
            self.assertEqual(set(head.required_parameters()), parameter_names)
            self.assertEqual(set(head.get_parameter_specs()), parameter_names)

    def test_one_stage_heads_construct_against_supported_torchvision_api(self):
        # Construction is independent of a checkpoint.  Stub the expensive
        # ViTDet backbone so this verifies the torchvision one-stage API and
        # parameter wiring without turning a contract test into GPU training.
        class BuildOnlyBackbone(nn.Module):
            out_channels = 256

        parameters = {
            "vitdet_retinanet": {
                "head_score_thresh": 0.01, "head_nms_thresh": 0.5,
                "head_detections_per_img": 100, "head_topk_candidates": 1000,
            },
            "vitdet_fcos": {
                "head_score_thresh": 0.01, "head_nms_thresh": 0.5,
                "head_detections_per_img": 100, "head_topk_candidates": 1000,
                "fcos_center_sampling_radius": 1.5,
            },
        }
        with patch("tasks.detection.heads._VitDetBackbone",
                   side_effect=lambda args: BuildOnlyBackbone()):
            for name, head_params in parameters.items():
                with self.subTest(head=name):
                    model = DETECTION_HEAD_TO_CLASS[name].build_model(
                        SimpleNamespace(
                            nb_classes=2, det_min_size=64, det_max_size=64,
                            detection_head_params=head_params))
                    self.assertEqual(model.backbone.out_channels, 256)

    def test_detr_obeys_detection_train_and_inference_contract(self):
        class TinyPyramid(nn.Module):
            out_channels = 256

            def forward(self, images):
                return {"2": images[:, :1].repeat(1, 256, 1, 1)}

        params = {
            "detr_num_queries": 20, "detr_score_thresh": 0.01,
            "detr_detections_per_img": 10, "detr_feature_size": 8,
            "detr_encoder_layers": 1, "detr_decoder_layers": 1,
        }
        with patch("tasks.detection.heads._VitDetBackbone",
                   side_effect=lambda args: TinyPyramid()):
            model = DETECTION_HEAD_TO_CLASS["vitdet_detr"].build_model(
                SimpleNamespace(nb_classes=2, detection_head_params=params))
        image = torch.rand(3, 32, 32)
        target = {"boxes": torch.tensor([[4., 5., 20., 24.]]),
                  "labels": torch.tensor([1], dtype=torch.int64)}
        model.train()
        losses = model([image], [target])
        self.assertEqual(set(losses), {"loss_detr_ce", "loss_detr_bbox", "loss_detr_giou"})
        self.assertTrue(all(torch.isfinite(loss).item() for loss in losses.values()))
        model.eval()
        with torch.no_grad():
            output = model([image])[0]
        self.assertTrue({"boxes", "scores", "labels"} <= set(output))

    def test_cascade_rcnn_obeys_inference_contract(self):
        class TinyPyramid(nn.Module):
            out_channels = 256

            def forward(self, images):
                source = images[:, :1].repeat(1, 256, 1, 1)
                return {str(level): F.adaptive_avg_pool2d(
                    source, (max(1, images.shape[-2] // (4 * 2 ** level)),
                             max(1, images.shape[-1] // (4 * 2 ** level))))
                    for level in range(5)}

        params = {
            "head_box_score_thresh": 0.01, "head_detections_per_img": 10,
            "rpn_nms_thresh": 0.7, "box_nms_thresh": 0.5,
            "cascade_iou_stage1": 0.5, "cascade_iou_stage2": 0.6,
            "cascade_iou_stage3": 0.7,
        }
        with patch("tasks.detection.heads._VitDetBackbone",
                   side_effect=lambda args: TinyPyramid()):
            model = DETECTION_HEAD_TO_CLASS["vitdet_cascade_rcnn"].build_model(
                SimpleNamespace(nb_classes=2, det_min_size=32, det_max_size=32,
                                detection_head_params=params))
        model.rpn._post_nms_top_n["training"] = 10
        model.rpn._post_nms_top_n["testing"] = 10
        target = {"boxes": torch.tensor([[4., 5., 20., 24.]]),
                  "labels": torch.tensor([1], dtype=torch.int64)}
        model.train()
        losses = model([torch.rand(3, 32, 32)], [target])
        self.assertEqual(len(losses), 8)  # RPN losses + 3 classifier/box pairs
        self.assertTrue(all(torch.isfinite(loss).item() for loss in losses.values()))
        model.eval()
        with torch.no_grad():
            output = model([torch.rand(3, 32, 32)])[0]
        self.assertTrue({"boxes", "scores", "labels"} <= set(output))

    def test_one_stage_templates_validate_as_separate_outer_candidates(self):
        project = Path(__file__).resolve().parents[1]
        templates = {
            "detection-challenger-retinanet-manifest.json": "vitdet_retinanet",
            "detection-challenger-fcos-manifest.json": "vitdet_fcos",
            "detection-challenger-cascade-rcnn-manifest.json": "vitdet_cascade_rcnn",
            "detection-challenger-detr-manifest.json": "vitdet_detr",
        }
        catalogue = build_strategy_catalogue()
        for filename, head_name in templates.items():
            with self.subTest(template=filename):
                payload = json.loads((project / "docs" / "templates" / filename).read_text())
                proposal = validate_composite_proposal(payload, catalogue)
                self.assertEqual(proposal.components["detection_head"], head_name)
                self.assertEqual(proposal.research_metadata["family"], "detection_head")

    def test_detection_head_is_a_first_class_manifest_component(self):
        proposal = validate_composite_proposal(
            _manifest(), build_strategy_catalogue())

        self.assertEqual(
            tuple(proposal.components),
            ("peft", "augmentation", "optimization", "loss_regularization",
             "detection_head"),
        )
        self.assertEqual(proposal.task_metadata, {"plugin": "object_detection"})
        self.assertIn("detection_head", proposal.implementation_ids)
        self.assertEqual(
            proposal.args["detection_head_params"]["rpn_nms_thresh"], 0.7)
        self.assertIn("head_box_score_thresh", proposal.search_space)

    def test_fixed_and_tuned_head_values_share_model_parameter_mapping(self):
        proposal = validate_composite_proposal(
            _manifest(), build_strategy_catalogue())
        base = SimpleNamespace(detection_head_params={"obsolete": 1})
        strategy = StrategySpec(
            name="head-contract", method_name=proposal.method_name, tags=(),
            args=proposal.args, hypothesis="", rationale="",
            search_space=proposal.search_space)
        args = apply_strategy_to_args(base, strategy)
        args.head_box_score_thresh = 0.12
        args = _sync_head_params(args, proposal.search_space)

        self.assertEqual(args.detection_head, "vitdet_fasterrcnn")
        self.assertEqual(args.detection_head_params["head_box_score_thresh"], 0.12)
        self.assertEqual(args.detection_head_params["rpn_nms_thresh"], 0.7)
        self.assertEqual(args.detection_head_params["box_nms_thresh"], 0.5)

    def test_detection_manifest_requires_all_required_head_parameters(self):
        payload = _manifest()
        payload["detection_head"]["fixed_parameters"] = [
            {"name": "head_detections_per_img", "value": 100},
        ]
        with self.assertRaisesRegex(CompositeProposalError, "missing"):
            validate_composite_proposal(payload, build_strategy_catalogue())

    def test_numeric_rebrand_cannot_allocate_another_outer_strategy(self):
        catalogue = build_strategy_catalogue()
        first = validate_composite_proposal(_manifest(), catalogue)
        with tempfile.TemporaryDirectory() as temporary:
            memory = ResearchMemory(str(Path(temporary) / "memory.json"))
            memory.record_round({
                "round_idx": 1,
                "challenger": {"proposal": {
                    "fingerprint": first.fingerprint,
                    "mechanism_key": first.mechanism_key,
                    "research": first.research_metadata,
                }},
            })
            repeated_family = deepcopy(_manifest())
            repeated_family["research"]["strategy_family"] = "other_head_label"
            rebrand = validate_composite_proposal(repeated_family, catalogue)
            with self.assertRaisesRegex(WorkflowError, "structural mechanism"):
                AutoResearchWorkflow._assert_new_strategy(rebrand, memory)

            continuation = deepcopy(_manifest())
            continuation["research"]["strategy_mode"] = "continuation"
            continuation["research"]["continuation_reason"] = "boundary_hit"
            continuation["research"]["continuation_evidence"] = [
                "reports/TTR-001.yaml: best trial reached the upper bound",
            ]
            continued = validate_composite_proposal(continuation, catalogue)
            with self.assertRaisesRegex(WorkflowError, "cannot execute a continuation"):
                AutoResearchWorkflow._assert_new_strategy(continued, memory)


if __name__ == "__main__":
    unittest.main()
