"""Object-detection task adapter (SSDD, ViTDet-style detector).

The task owns data semantics, model construction, the detection trainer,
and mAP evaluation; the research controller consumes ``MetricReport`` with
the ``bbox_mAP`` primary metric. Collaboration uses same-image, multi-scale
feature-pyramid distillation and never assumes aligned detector proposals.
"""

from __future__ import annotations

import copy
import os
import random

import numpy as np
import torch

# Importing this module registers the task-owned four-space components
# (ssdd_det augmentation, standard_detection loss) into the shared registries.
import tasks.detection.strategies  # noqa: F401
from tasks.detection.data import build_ssdd_loaders
from tasks.detection.evaluate import (
    DetectionPrediction, evaluate_detection)
from tasks.detection.heads import DETECTION_HEAD_TO_CLASS
from tasks.detection.trainer import evaluate_det
from tasks.registry import MetricReport, TrainingResult, register_task
from util import misc


class ObjectDetectionTask:
    id = "object_detection"

    def strategy_schema(self):
        from tasks.strategy_schema import legacy_strategy_schema
        return legacy_strategy_schema(detection=True)

    def distillation_adapters(self):
        from tasks.detection.distillation import DetectionFPNFeatureAdapter
        adapter = DetectionFPNFeatureAdapter()
        return {adapter.id: adapter}

    def train(self, request):
        from engine.cli_args import get_args_parser
        from engine.config import apply_experiment_config
        from engine.metrics import report_from_args
        from tasks.detection.trainer import run_detection_fixed_training
        args = get_args_parser().parse_args([])
        apply_experiment_config(args, request.config)
        vars(args).update(request.parameters, seed=request.seed, epochs=request.epochs)
        if request.teacher_checkpoint:
            raise ValueError(
                "Detection teacher training is owned by the champion-challenger "
                "runner, which preserves detector architecture metadata")
        if request.initial_checkpoint:
            args.finetune = request.initial_checkpoint
        result = run_detection_fixed_training(args, request.directory, "best.pth")
        return TrainingResult(report_from_args(result["accuracy"], args),
                              result["checkpoint"], request.parameters, result)

    def restore(self, checkpoint, args=None):
        if args is None:
            raise ValueError("Detection restore requires the frozen model configuration")
        model = self.build_model(args)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(payload.get("model", payload), strict=True)
        return model.to(args.device)

    def preflight(self, protocol):
        from pathlib import Path
        dataset = protocol.get("dataset", {})
        return {"train_annotation": Path(str(dataset.get("ann_train", ""))).is_file(),
                "validation_annotation": Path(str(dataset.get("ann_val", ""))).is_file(),
                "image_directory": Path(str(dataset.get("img_dir", ""))).is_dir()}

    def validate_config(self, config):
        dataset = config.get("dataset") or {}
        head_config = (config.get("task") or {}).get("detection_head") or {}
        head = head_config.get("id") if isinstance(head_config, dict) else head_config
        if not head:
            raise ValueError("object_detection requires task.detection_head.id")
        if int(dataset.get("num_classes", 0)) < 2:
            raise ValueError(
                "object_detection dataset.num_classes must include background "
                "and be at least 2")
        if head not in DETECTION_HEAD_TO_CLASS:
            raise ValueError(f"Unknown detection_head {head!r}")
        collaboration = config.get("collaboration") or {}
        research = config.get("research") or {}
        mode = collaboration.get(
            "mode", research.get("collaboration_mode", "never"))
        if mode != "never":
            adapter = collaboration.get("adapter")
            if adapter and adapter not in self.distillation_adapters():
                raise ValueError(f"Unknown detection distillation adapter {adapter!r}")
            if int(collaboration.get(
                    "search_trials", research.get(
                        "collaboration_trials", 0))) != 0:
                raise ValueError(
                    "Detection feature distillation uses a fixed preregistered "
                    "weight; collaboration.search_trials must be 0")
            if mode == "always" and int(
                    collaboration.get(
                        "training_epochs", research.get(
                            "collaboration_epochs", 0))) < 1:
                raise ValueError(
                    "Unconditional detection distillation requires at least "
                    "one collaboration training epoch")

    def output_signature(self, config):
        from engine.cli_args import get_args_parser
        from engine.config import apply_experiment_config
        from tasks.detection.distillation import detection_output_signature
        args = get_args_parser().parse_args([])
        apply_experiment_config(args, config)
        return detection_output_signature(args)

    def validation_loader(self, config):
        from engine.cli_args import get_args_parser
        from engine.config import apply_experiment_config
        args = get_args_parser().parse_args([])
        apply_experiment_config(args, config)
        return build_ssdd_loaders(args, is_train=False)[1]

    def evaluate_pair(self, args, champion, challenger, validation_loader,
                      device, thresholds, history):
        del thresholds
        from tasks.detection.distillation import (
            DetectionFeatureDistillationTrainer,
        )
        from tasks.distillation import decide_distillation
        trainer = DetectionFeatureDistillationTrainer(
            args, champion, challenger, device=device,
            distill_weight=getattr(args, "collab_distill_weight", 0.15))
        independent = trainer.evaluate(validation_loader)
        collaboration = ((getattr(args, "resolved_config", {}) or {}).get(
            "collaboration") or {})
        rounds_used = sum(
            previous.get("collaboration") is not None for previous in history)
        maximum_rounds = int(getattr(args, "max_collaboration_rounds", 0))
        policy = {
            "mode": getattr(args, "collaboration_mode", "auto"),
            "training_epochs": getattr(args, "collab_epochs", 0),
            "max_collaboration_rounds": (
                maximum_rounds if maximum_rounds >= 0 else 2 ** 31 - 1),
            "on_incompatible": collaboration.get("on_incompatible", "error"),
        }
        admission = decide_distillation(
            trainer.compatibility, policy,
            recommendation=challenger.get("proposal", {}).get(
                "research", {}).get("collaboration_recommendation", "defer"),
            evidence={
                "available": False,
                "reason": "unconditional mode does not require diversity evidence",
            },
            rounds_used=rounds_used)
        admission.update(adapter=trainer.adapter.identity(),
                         gate_version="task_distillation_policy_v1")
        diversity = {
            "kl_divergence": None, "js_divergence": None,
            "js_temperature": None, "feature_cka": None,
            "feature_layer_a": None, "feature_layer_b": None,
            "metric_protocol": "bbox_mAP", "feature_distance": None,
            "disagreement": {}, "oracle_accuracy": None,
            "oracle_gain": None, "per_class_acc_a": [],
            "per_class_acc_b": [], "kt_matrix": {},
        }
        return trainer, independent, diversity, admission

    def build_data(self, args):
        return build_ssdd_loaders(args, is_train=True)

    def build_model(self, args):
        head = getattr(args, "detection_head", None)
        if not head:
            raise ValueError("Detection head must be supplied by task configuration")
        return DETECTION_HEAD_TO_CLASS[head].build_model(args)

    def load_pretrained(self, model, args):
        # Backbone weights load inside build_model; the checkpoint identity is
        # recorded in the study context key for run isolation.
        return model

    def evaluate(self, model, loader, args):
        result = evaluate_det(model, loader, torch.device(args.device), args)
        fine_iou = {
            f"AP{int(round(float(threshold) * 100))}": float(value)
            for threshold, value in result.get("bbox_ap_by_iou", {}).items()
            if float(threshold) >= 0.80}
        return MetricReport(
            "bbox_mAP", float(result["mAP"]), direction="maximize", scale="fraction",
            metrics={"mAP50": float(result["mAP50"]),
                     "mAP75": float(result["mAP75"]), **fine_iou})

    def smoke_test(self, args):
        """One-batch forward/backward + single-batch evaluator check (CPU)."""
        small = copy.deepcopy(args)
        small.det_min_size = 224
        small.det_max_size = 320
        small.batch_size = 1
        train_loader, val_loader = build_ssdd_loaders(small, is_train=True)
        model = self.build_model(small)
        device = torch.device("cpu")
        model.to(device)

        images, targets = next(iter(train_loader))
        images = [im.to(device) for im in images]
        targets = [{
            key: (value.to(device) if torch.is_tensor(value) else value)
            for key, value in target.items()
        } for target in targets]
        loss_dict = model(images, targets)
        total = sum(loss for loss in loss_dict.values())
        assert torch.isfinite(total).item(), "detection loss is not finite"
        total.backward()
        print("smoke: loss dict:", {k: round(float(v.detach()), 4)
                                    for k, v in loss_dict.items()})

        model.eval()
        with torch.no_grad():
            outputs = model(images)
        predictions = {
            int(target["image_id"]): DetectionPrediction(
                output["boxes"].cpu(), output["scores"].cpu(),
                output["labels"].cpu())
            for output, target in zip(outputs, targets)}
        ground_truth = {
            int(target["image_id"]): {
                key: value.cpu() for key, value in target.items()
                if key != "image_id"}
            for target in targets}
        metric = evaluate_detection(predictions, ground_truth)
        print(f"smoke: single-batch mAP={metric['mAP']:.4f} "
              f"mAP50={metric['mAP50']:.4f} images={metric['num_images']}")
        print("smoke test OK")

    def supports_distillation(self, champion=None, challenger=None):
        return True

    def run(self, args):
        # Per-rank seeds (mirrors classification's main_manual): data shards
        # come from DistributedSampler, so rank-divergent augmentation streams
        # are expected; the train-percent subset uses its own random.Random.
        seed = int(args.seed) + misc.get_rank()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        from strategies.components import discover_strategy_plugins
        discover_strategy_plugins()

        mode = getattr(args, "mode", "manual")
        if mode == "smoke":
            self.smoke_test(args)
            return {"status": "smoke_ok"}
        if mode == "optuna":
            from tasks.detection.trainer import create_detection_objective
            from trainer.optuna_objective import run_optuna_study
            return run_optuna_study(
                args,
                objective=create_detection_objective(
                    args, torch.device(args.device)))
        if mode == "champion_challenger":
            from tasks.detection.orchestrator import (
                run_detection_champion_challenger)
            return run_detection_champion_challenger(args)
        from tasks.detection.trainer import run_detection_fixed_training
        checkpoint_dir = os.path.join(
            getattr(args, "output_dir", "outputs"), "detection")
        result = run_detection_fixed_training(
            args, checkpoint_dir, "manual_det_best.pth")
        print(f"Manual detection training: mAP={result['accuracy']:.4f} "
              f"mask_mAP={result.get('mask_accuracy', 0.0):.4f} "
              f"best_epoch={result['best_epoch']}")
        return result


register_task(ObjectDetectionTask())
