"""Champion-challenger orchestration for the detection task.

Subclasses ``engine.orchestrator.ChampionChallengerOrchestrator`` with the
detection primitives: the fixed round-0 ViTDet-style baseline, the detection
Optuna objective for stage-1, the detection protocol study identity, and
same-image detection loaders for feature-pyramid collaboration.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os

import torch

from engine.memory import ResearchMemory
from engine.orchestrator import (
    AdmissionThresholds,
    ChampionChallengerOrchestrator,
    StrategySpec,
    apply_strategy_to_args,
    estimate_optuna_trial_budget,
    strategy_loader_for_round,
)
from tasks.detection.plugin import ObjectDetectionTask
from util import misc

REFINED_CHECKPOINT = (
    "/home/xyd/project/refined_checkpoint-80.pth")


def detection_baseline_parameters(args):
    """Immutable round-0 detection configuration recorded with the champion."""
    names = (
        "model", "finetune", "finetune_method", "dataset_name",
        "detection_train_ann", "detection_val_ann",
        "detection_img_dir", "detection_category_ids", "nb_classes",
        "detection_train_percent",
        "det_min_size", "det_max_size", "det_patch_size", "det_window_size",
        "batch_size", "epochs", "accum_iter", "lr", "weight_decay",
        "warmup_epochs", "warmup_type", "layer_decay", "drop_path",
        "optimizer", "augmentation_strategy", "optimization_strategy",
        "loss_regularization_strategy", "adam_beta1", "adam_beta2",
        "clip_grad", "amp", "eval_every", "seed", "multistep_milestones",
        "multistep_gamma",
    )
    return {name: getattr(args, name) for name in names if hasattr(args, name)}


def detection_baseline_fingerprint(args):
    payload = detection_baseline_parameters(args)
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return f"det-baseline-{digest}"


def detection_build_baseline_args(base_args):
    """Round-0 detector configuration from the profile's ``baseline:``."""
    args = copy.deepcopy(base_args)
    baseline = dict(getattr(base_args, "baseline_config", {}) or {})
    args.model = baseline.get("model", "vit_b_det")
    args.finetune_method = baseline.get("finetune_method", "full")
    args.finetune = baseline.get(
        "finetune", getattr(base_args, "finetune", REFINED_CHECKPOINT))
    args.augmentation_strategy = baseline.get(
        "augmentation_strategy", "ssdd_det")
    args.optimization_strategy = baseline.get(
        "optimization_strategy", "standard_optimizer_cosine")
    args.loss_regularization_strategy = baseline.get(
        "loss_regularization_strategy", "standard_detection")
    args.batch_size = int(baseline.get("batch_size", 2))
    args.epochs = int(baseline.get("epochs", 12))
    args.accum_iter = int(baseline.get("accum_iter", 1))
    args.lr = float(baseline.get("lr", 1e-3))
    args.weight_decay = float(baseline.get("weight_decay", 0.1))
    args.adam_beta1 = float(baseline.get("adam_beta1", 0.9))
    args.adam_beta2 = float(baseline.get("adam_beta2", 0.999))
    args.warmup_epochs = int(baseline.get("warmup_epochs", 1))
    args.warmup_type = baseline.get("warmup_type", "linear")
    args.warmup_lr = float(baseline.get("warmup_lr", 1e-6))
    args.min_lr = float(baseline.get("min_lr", 0.0))
    args.layer_decay = float(baseline.get("layer_decay", 0.7))
    args.drop_path = float(baseline.get("drop_path", 0.1))
    args.optimizer = baseline.get("optimizer", "adamw")
    args.clip_grad = float(baseline.get("clip_grad", 1.0))
    args.det_min_size = int(baseline.get(
        "min_size", getattr(args, "det_min_size", 640)))
    args.det_max_size = int(baseline.get(
        "max_size", getattr(args, "det_max_size", 640)))
    args.multistep_milestones = list(baseline.get(
        "multistep_milestones", getattr(args, "multistep_milestones", [])))
    args.multistep_gamma = float(baseline.get(
        "multistep_gamma", getattr(args, "multistep_gamma", 0.1)))
    args.start_epoch = 0
    args.resume = ""
    args.tta = False
    args.amp = bool(baseline.get("amp", False))
    args.eval_every = int(baseline.get("eval_every", 4))
    args.strategy_name = "sar_rsi_vitdet_baseline"
    args.strategy_tags = "baseline,model:vit_b_det,train_scope:full"
    return args


def detection_study_context_key(strategy, args):
    """Study identity for one detection strategy schema and protocol."""
    from models.registry import checkpoint_identity
    from tasks.detection.data import detection_protocol_identity

    payload = {
        "strategy_study_key": strategy.study_key,
        "detection_protocol": detection_protocol_identity(args),
        "detection_head": getattr(args, "detection_head", None),
        "detection_head_params": dict(
            getattr(args, "detection_head_params", {}) or {}),
        "checkpoint": checkpoint_identity(
            getattr(args, "finetune", ""), include_sha256=True),
        "epochs": getattr(args, "epochs", None),
        "batch_size": getattr(args, "batch_size", None),
        "accum_iter": getattr(args, "accum_iter", None),
        "amp": bool(getattr(args, "amp", False)),
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class DetectionChampionChallengerOrchestrator(ChampionChallengerOrchestrator):
    """Champion-challenger loop with the detection training/eval primitives."""

    def build_study_context_key(self, strategy, args):
        return detection_study_context_key(strategy, args)

    def _validation_loader(self):
        from tasks.detection.data import build_ssdd_loaders
        return build_ssdd_loaders(self.base_args, is_train=False)[1]

    def _collaboration_loader(
            self, champion_strategy, champion_params,
            challenger_strategy, challenger_params):
        del champion_strategy, champion_params
        from engine.orchestrator import merge_params_to_args
        from tasks.detection.data import build_ssdd_loaders
        args = merge_params_to_args(
            apply_strategy_to_args(self.base_args, challenger_strategy),
            challenger_params)
        # Both frozen teacher and student consume the exact same augmented
        # image list. Each detector retains its own native preprocessing.
        return build_ssdd_loaders(args, is_train=True)[0]

    def run_fixed_baseline(self, round_idx):
        from tasks.detection.trainer import run_detection_fixed_training

        args = detection_build_baseline_args(self.base_args)
        checkpoint_dir = os.path.join(
            str(self._round_directory(round_idx)), "baseline")
        result = run_detection_fixed_training(
            args, checkpoint_dir, "sar_rsi_vitdet_baseline_best.pth")
        strategy = StrategySpec(
            name="sar_rsi_vitdet_baseline",
            method_name="full",
            tags=("baseline", "model:vit_b_det", "train_scope:full"),
            args=detection_baseline_parameters(args),
            hypothesis=(
                "A window-attention ViT-B detector fine-tuned from MAE "
                "weights with SimpleFPN and layer-wise LR decay."),
            rationale=(
                "Round 0 reproduces the protocol's fixed ViTDet-style "
                "baseline before AutoResearch proposes new mechanisms."),
            proposal_metadata={
                "source": "fixed_baseline",
                "role": "initial_champion",
                "fingerprint": detection_baseline_fingerprint(args),
            },
        )
        candidate = self._candidate_record(
            strategy, detection_baseline_parameters(args),
            result["accuracy"], result["checkpoint"], "fixed_baseline")
        candidate["best_epoch"] = result["best_epoch"]
        candidate["per_class_accuracy"] = result.get(
            "per_class_accuracy", [])
        candidate["per_class_totals"] = result.get("per_class_totals", [])
        return candidate, {
            "model": args.model,
            "finetune_method": args.finetune_method,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "input_size": args.det_max_size,
            "scope_description": (
                "window-attention ViT-B + SimpleFPN + Faster R-CNN head "
                "(full fine-tune)"),
            "metric_label": "Validation mAP",
            "train_transform": (
                "LSJ flip/resize/crop/pad"
                if getattr(args, "augmentation_strategy", None)
                == "ssdd_det_lsj"
                else "keep-ratio resize + square pad"),
            "eval_transform": "ToTensor, keep-ratio resize",
            "precision": "amp" if args.amp else "fp32",
            "optuna": False,
            "manifest_consumed": False,
        }

    def run_stage1(self, strategy, round_idx):
        from tasks.detection.trainer import (
            create_detection_objective, run_detection_fixed_training)
        from trainer.optuna_objective import run_optuna_study

        print(f"\n--- Independent challenger search: {strategy.name} ---")
        args = apply_strategy_to_args(self.base_args, strategy)
        checkpoint_dir = os.path.join(
            str(self._round_directory(round_idx)), "independent")
        if "lr" not in strategy.args:
            args.lr = None

        world_size = misc.get_world_size()
        if not strategy.search_space:
            print("Search space is empty; running the fixed candidate once.")
            args.mode = "manual"
            result = run_detection_fixed_training(
                args, checkpoint_dir, "fixed_candidate_best.pth")
            params = dict(strategy.args)
            if params.get("lr") is None:
                params["lr"] = (
                    params.get("blr", args.blr)
                    * args.batch_size * args.accum_iter * world_size / 256)
            return params, float(result["accuracy"]), result["checkpoint"]

        args.mode = "optuna"
        args.n_trials = estimate_optuna_trial_budget(
            strategy.search_space, self.stage1_trials)
        args.n_trials_is_total = True
        args.sampler = "tpe"
        context_key = self.build_study_context_key(strategy, args)
        args.study_name = f"challenger_{context_key}"
        args.study_schema_hash = context_key
        args.save_trial_checkpoints = True
        args.trial_checkpoint_dir = checkpoint_dir
        print(f"Total Optuna budget: {args.n_trials} trials")
        study = run_optuna_study(
            args,
            objective=create_detection_objective(args, self.device))

        if world_size > 1:
            # Followers get the master's best-trial result (or its error) via
            # broadcast so every rank returns identical values to the round.
            payload = [None, None, None, None]  # params, acc, ckpt, error
            if misc.is_main_process():
                try:
                    if study is None or study.best_trial is None:
                        raise RuntimeError(
                            "Challenger search produced no completed trial")
                    checkpoint = study.best_trial.user_attrs.get(
                        "checkpoint_path")
                    if not checkpoint or not os.path.isfile(checkpoint):
                        raise RuntimeError(
                            "Best challenger trial did not produce a "
                            "reusable checkpoint")
                    params = {**strategy.args, **study.best_trial.params}
                    if params.get("lr") is None:
                        params["lr"] = (
                            params.get("blr", args.blr)
                            * args.batch_size * args.accum_iter
                            * world_size / 256)
                    payload = [params, float(study.best_trial.value),
                               checkpoint, None]
                except Exception as exc:
                    payload = [None, None, None,
                               f"{type(exc).__name__}: {exc}"]
            torch.distributed.broadcast_object_list(payload, src=0)
            if payload[3]:
                raise RuntimeError(payload[3])
            return payload[0], payload[1], payload[2]

        if study.best_trial is None:
            raise RuntimeError("Challenger search produced no completed trial")
        checkpoint = study.best_trial.user_attrs.get("checkpoint_path")
        if not checkpoint or not os.path.isfile(checkpoint):
            raise RuntimeError(
                "Best challenger trial did not produce a reusable checkpoint")
        params = {**strategy.args, **study.best_trial.params}
        if params.get("lr") is None:
            params["lr"] = (
                params.get("blr", args.blr)
                * args.batch_size * args.accum_iter * world_size / 256)
        return params, float(study.best_trial.value), checkpoint


def run_detection_champion_challenger(args):
    manifest = getattr(args, "strategy_manifest", None)
    memory = ResearchMemory(
        getattr(args, "research_memory_file", "research_memory.json"))
    if getattr(args, "resolved_config", None) and misc.is_main_process():
        memory.configure_protocol(
            getattr(args, "research_policy", None),
            getattr(args, "protocol_hash", None))
    round_idx = memory.get_next_round_idx()
    strategy_loader = strategy_loader_for_round(round_idx, manifest)
    thresholds = AdmissionThresholds(
        max_accuracy_gap=getattr(args, "admission_max_accuracy_gap", 3.0),
        min_disagreement=getattr(args, "admission_min_disagreement", 0.08),
        max_disagreement=getattr(args, "admission_max_disagreement", 0.25),
        min_kl_divergence=getattr(
            args, "admission_min_kl_divergence", 0.05),
        min_js_divergence=getattr(
            args, "admission_min_js_divergence", 0.002),
        min_feature_distance=getattr(
            args, "admission_min_feature_distance", 0.01),
        min_oracle_gain=getattr(args, "admission_min_oracle_gain", 0.2),
        min_bidirectional_count=getattr(
            args, "admission_min_bidirectional_count", 1),
        representation_quantile=getattr(
            args, "admission_representation_quantile", 0.50),
        min_representation_history=getattr(
            args, "admission_min_representation_history", 4),
    )
    orchestrator = DetectionChampionChallengerOrchestrator(
        base_args=args,
        strategy_loader=strategy_loader,
        memory=memory,
        stage1_trials=getattr(args, "research_trials", 0),
        collaboration_epochs=getattr(args, "collab_epochs", 0),
        thresholds=thresholds,
        task=ObjectDetectionTask(),
    )
    orchestrator.run()
