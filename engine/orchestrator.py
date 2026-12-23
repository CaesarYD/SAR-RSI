"""One-round champion-challenger executor for iterative fine-tuning research."""

from __future__ import annotations

import math
import copy
import datetime
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Tuple

import torch
import yaml
from torch.utils.data import Dataset

from trainer.collaboration_search import run_collaboration_search
from engine.proposer import (
    CompositeProposalError,
    ManifestStrategyLoader,
)
from engine.memory import ResearchMemory
from engine.analysis import write_round_analysis
from engine.artifacts import experiment_directory_from_args
from util import misc
from engine.metrics import metric_value, compare_candidates, report_from_args


# Legacy fallbacks only: configured runs read the immutable round-0 values
# from the selected profile's ``baseline:`` section (``build_baseline_args``
# prefers ``base_args.baseline_config``). These constants exist solely so the
# historical no-config command line still reproduces the old protocol.
BASELINE_BATCH_SIZE = 25
BASELINE_EPOCHS = 20
BASELINE_LR = 1e-3
BASELINE_CHECKPOINT = (
    "/home/xyd/project/checkpoint-800.pth")


@dataclass(frozen=True)
class StrategySpec:
    name: str
    method_name: str
    tags: Tuple[str, ...]
    args: dict = field(default_factory=dict)
    hypothesis: str = ""
    rationale: str = ""
    expected_strengths: Tuple[str, ...] = ()
    risks: Tuple[str, ...] = ()
    search_space: dict = field(default_factory=dict, compare=False)
    study_key: str = ""
    proposal_metadata: dict = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class AdmissionThresholds:
    max_accuracy_gap: float = 3.0
    # Retained for CLI/schema compatibility; correctness disagreement is now
    # diagnostic rather than a hard collaboration gate.
    min_disagreement: float = 0.08
    max_disagreement: float = 0.25
    min_oracle_gain: float = 0.2
    min_bidirectional_count: int = 1
    min_kl_divergence: float = 0.05
    min_js_divergence: float = 0.002
    min_feature_distance: float = 0.01
    representation_quantile: float = 0.50
    min_representation_history: int = 4


def build_baseline_args(base_args):
    """Return the immutable SAR-RSI SOC/EOC round-0 configuration."""
    args = copy.deepcopy(base_args)
    baseline = dict(getattr(base_args, "baseline_config", {}) or {})
    # Preserve the historical protocol when no config is supplied, while
    # allowing a named experiment profile to define its own fixed baseline.
    # Dataset-protocol fields (sampling_protocol) belong to the resolved
    # protocol when the BaselineSpec does not declare one; the SOC-era
    # few-shot default must not clobber a TaskSpec-declared percent run.
    args.model = baseline.get("model", getattr(base_args, "model", "hivit_base"))
    args.finetune = baseline.get("finetune", getattr(
        base_args, "finetune", BASELINE_CHECKPOINT))
    args.sampling_protocol = baseline.get(
        "sampling_protocol", getattr(base_args, "sampling_protocol", "fewshot"))
    args.finetune_method = baseline.get("finetune_method", "hivit_last_n")
    args.hivit_tail_blocks = int(baseline.get("hivit_tail_blocks", 6))
    args.hivit_map_pretrain_norm = bool(baseline.get("hivit_map_pretrain_norm", False))
    args.augmentation_strategy = baseline.get("augmentation_strategy", "sar_rsi_mstar")
    args.optimization_strategy = baseline.get("optimization_strategy", "standard_optimizer_cosine")
    args.loss_regularization_strategy = baseline.get("loss_regularization_strategy", "standard_classification")
    args.batch_size = int(baseline.get("batch_size", BASELINE_BATCH_SIZE))
    args.epochs = int(baseline.get("epochs", BASELINE_EPOCHS))
    args.accum_iter = int(baseline.get("accum_iter", 1))
    args.lr = float(baseline.get("lr", BASELINE_LR))
    args.weight_decay = float(baseline.get("weight_decay", 1e-4))
    args.adam_beta1 = float(baseline.get("adam_beta1", 0.9))
    args.adam_beta2 = float(baseline.get("adam_beta2", 0.95))
    args.warmup_epochs = int(baseline.get("warmup_epochs", 1))
    args.warmup_type = baseline.get("warmup_type", "constant")
    args.warmup_lr = float(baseline.get("warmup_lr", 1e-5))
    args.min_lr = float(baseline.get("min_lr", 0.0))
    args.layer_decay = float(baseline.get("layer_decay", 1.0))
    args.drop_path = float(baseline.get("drop_path", 0.0))
    args.smoothing = float(baseline.get("smoothing", 0.0))
    args.mixup = float(baseline.get("mixup", 0.0))
    args.cutmix = float(baseline.get("cutmix", 0.0))
    args.cutmix_minmax = baseline.get("cutmix_minmax", None)
    args.start_epoch = 0
    args.resume = ""
    args.tta = bool(baseline.get("tta", False))
    args.sar_normalize = bool(baseline.get("sar_normalize", False))
    args.amp = bool(baseline.get("amp", False))
    args.sync_cuda_each_step = bool(baseline.get("sync_cuda_each_step", False))
    args.num_workers = int(baseline.get("num_workers", 0))
    args.eval_every = args.epochs
    args.strategy_name = "sar_rsi_hivit_last6_baseline"
    args.strategy_tags = "baseline,model:hivit,train_scope:last6"
    return args


def baseline_fingerprint(args):
    payload = baseline_parameters(args)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=True, default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return f"baseline-{digest}"


def baseline_parameters(args):
    names = (
        "model", "finetune", "finetune_method", "dataset_name",
        "sampling_protocol", "num_shots",
        "input_size", "batch_size", "epochs", "accum_iter", "lr", "min_lr",
        "augmentation_strategy", "optimization_strategy",
        "loss_regularization_strategy", "optimizer", "weight_decay",
        "warmup_epochs", "layer_decay", "drop_path", "smoothing",
        "mixup", "cutmix", "cutmix_minmax", "focal_loss_gamma",
        "global_pool", "hivit_tail_blocks", "hivit_map_pretrain_norm",
        "adam_beta1", "adam_beta2", "warmup_type", "warmup_lr",
        "mstar_center_crop", "sar_normalize", "sar_mean", "sar_std",
        "amp", "sync_cuda_each_step", "num_workers", "eval_every",
        "train_val_split",
    )
    return {name: getattr(args, name) for name in names if hasattr(args, name)}


def strategy_loader_for_round(round_idx, manifest):
    if round_idx == 0:
        return None
    if not manifest:
        raise ValueError(
            "AutoResearch rounds from round 001 require --strategy_manifest")
    return ManifestStrategyLoader(manifest)


class PairedViewDataset(Dataset):
    """Return aligned champion/challenger views and a stable sample index."""

    def __init__(self, champion_dataset, challenger_dataset):
        if len(champion_dataset) != len(challenger_dataset):
            raise ValueError("Champion and challenger datasets must have equal length")
        self.champion_dataset = champion_dataset
        self.challenger_dataset = challenger_dataset
        champion_rows = getattr(champion_dataset, "datas_list", None)
        challenger_rows = getattr(challenger_dataset, "datas_list", None)
        if champion_rows is not None and challenger_rows is not None:
            champion_paths = [row.impath for row in champion_rows]
            challenger_paths = [row.impath for row in challenger_rows]
            if champion_paths != challenger_paths:
                raise ValueError("Champion and challenger datasets are not aligned")

    def __len__(self):
        return len(self.champion_dataset)

    def __getitem__(self, index):
        champion_view, champion_target = self.champion_dataset[index]
        challenger_view, challenger_target = self.challenger_dataset[index]
        if champion_target != challenger_target:
            raise ValueError(f"Mismatched labels at sample {index}")
        return champion_view, challenger_view, champion_target, index


def infer_method_tags(method_name):
    tags = {f"method:{method_name}"}
    lowered = method_name.lower()
    for token in ("lora", "adapter", "vpt", "prompt", "ssf", "ia3"):
        if token in lowered:
            tags.add(f"module:{token}")
    if "full" in lowered:
        tags.add("train_scope:full")
    if "linear_probe" in lowered:
        tags.add("train_scope:head_only")
    return tuple(sorted(tags))


def apply_strategy_to_args(base_args, strategy):
    args = copy.deepcopy(base_args)
    args.finetune_method = strategy.method_name
    for key, value in strategy.args.items():
        setattr(args, key, value)
    args.fixed_strategy_params = tuple(strategy.args)
    args.strategy_search_space = dict(strategy.search_space)
    args.study_schema_hash = strategy.study_key
    args.strategy_name = strategy.name
    args.strategy_tags = ",".join(strategy.tags)
    return args


def build_study_context_key(strategy, args):
    """Isolate a persistent study to one method schema and data protocol."""
    from models.registry import checkpoint_identity, model_family
    from util.datasets_for_tune import dataset_protocol_identity

    payload = {
        "strategy_study_key": strategy.study_key,
        "model": getattr(args, "model", None),
        "model_family": model_family(args),
        "checkpoint": checkpoint_identity(args.finetune, include_sha256=True),
        "data_protocol": dataset_protocol_identity(args),
        "data_path": str(getattr(args, "data_path", "")),
        "input_size": getattr(args, "input_size", None),
        "epochs": getattr(args, "epochs", None),
        "batch_size": getattr(args, "batch_size", None),
        "accum_iter": getattr(args, "accum_iter", None),
        "amp": bool(getattr(args, "amp", False)),
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def merge_params_to_args(base_args, params):
    args = copy.deepcopy(base_args)
    for key, value in params.items():
        setattr(args, key, value)
    return args


def build_representation_reference(rounds):
    """Collect comparable representation metrics from completed old rounds."""
    reference = {"kl_divergence": [], "js_divergence": [], "feature_distance": []}
    for round_entry in rounds:
        pair = round_entry.get("independent_pair") or {}
        for name in reference:
            value = pair.get(name)
            if value is not None:
                numeric = float(value)
                if math.isfinite(numeric):
                    reference[name].append(numeric)
    return reference


def _empirical_percentile(value, reference):
    if value is None or not reference:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    # Mid-rank avoids assigning percentile 1.0 when all historical values are
    # tied, which previously made a non-diverse pair look maximally novel.
    less = sum(item < value for item in reference)
    equal = sum(item == value for item in reference)
    return (less + 0.5 * equal) / len(reference)


def assess_collaboration(
        champion_acc, challenger_acc, diversity, thresholds,
        representation_reference=None, gate_enabled=True, mode="auto",
        strategy_recommendation=None):
    if mode not in {"always", "never", "auto"}:
        raise ValueError(f"Unknown collaboration mode: {mode!r}")
    disagreement = diversity["disagreement"]["disagreement_rate"]
    oracle_gain = diversity["oracle_gain"]
    disagreement_detail = diversity["disagreement"]
    champion_only = int(disagreement_detail.get("a_correct_b_wrong", 0))
    challenger_only = int(disagreement_detail.get("a_wrong_b_correct", 0))
    signed_accuracy_gap = champion_acc - challenger_acc
    accuracy_gap = abs(signed_accuracy_gap)
    kl_divergence = diversity.get("kl_divergence")
    js_divergence = diversity.get("js_divergence")
    feature_distance = diversity.get("feature_distance")

    def _passes(value, threshold):
        return (
            value is not None
            and math.isfinite(float(value))
            and float(value) >= float(threshold))

    output_diverse = (
        _passes(kl_divergence, thresholds.min_kl_divergence)
        or _passes(js_divergence, thresholds.min_js_divergence))
    feature_diverse = (
        feature_distance is None
        or _passes(feature_distance, thresholds.min_feature_distance))
    representation_minimum = output_diverse and feature_diverse

    standard_checks = {
        "accuracy_gap": accuracy_gap <= thresholds.max_accuracy_gap,
        "oracle_gain": oracle_gain >= thresholds.min_oracle_gain,
        "champion_only_correct": (
            champion_only >= thresholds.min_bidirectional_count),
        "challenger_only_correct": (
            challenger_only >= thresholds.min_bidirectional_count),
    }

    reference = representation_reference or {}
    kl_reference = reference.get("kl_divergence", ())
    js_reference = reference.get("js_divergence", ())
    feature_reference = reference.get("feature_distance", ())
    kl_percentile = _empirical_percentile(
        kl_divergence, kl_reference)
    js_percentile = _empirical_percentile(
        js_divergence, js_reference)
    feature_percentile = _empirical_percentile(
        feature_distance, feature_reference)
    output_percentiles = [
        value for value in (kl_percentile, js_percentile)
        if value is not None]
    output_percentile = (
        sum(output_percentiles) / len(output_percentiles)
        if output_percentiles else None)
    enough_output_history = (
        max(len(kl_reference), len(js_reference))
        >= thresholds.min_representation_history)
    enough_feature_history = (
        feature_distance is None
        or len(feature_reference) >= thresholds.min_representation_history)
    enough_history = enough_output_history and enough_feature_history
    percentiles = [
        value for value in (output_percentile, feature_percentile)
        if value is not None]
    representation_score = (
        sum(percentiles) / len(percentiles) if percentiles else None)
    representation_adaptive = (
        enough_history
        and representation_score is not None
        and representation_score >= thresholds.representation_quantile
        and representation_minimum
        and all(
            value >= thresholds.representation_quantile
            for value in percentiles))
    # Before enough comparable pairs exist, conservative absolute floors keep
    # the representation path usable instead of disabling collaboration.
    representation_high = (
        representation_adaptive if enough_history
        else representation_minimum)
    representation_gate_source = (
        "historical_percentile" if enough_history else "cold_start_absolute")
    standard_checks["representation_diversity"] = representation_high
    exploratory_checks = {
        "accuracy_gap": standard_checks["accuracy_gap"],
        # Full soft distillation uses every teacher distribution, so
        # representation difference itself is the transferable signal.
        "representation_diversity": representation_high,
    }

    diagnostic_standard_reasons = sorted(
        name for name, passed in standard_checks.items() if not passed)
    diagnostic_exploratory_reasons = sorted(
        name for name, passed in exploratory_checks.items() if not passed)
    recommendation = str(strategy_recommendation or "defer").lower()
    if mode == "never":
        decision = "user_disabled"
        active_checks = {"user_policy": False}
        standard_reasons = []
        exploratory_reasons = []
        reasons = ["task_spec collaboration.mode is never"]
        gate_version = "user_policy_v1"
    elif mode == "always":
        decision = "user_required"
        active_checks = {"independent_evaluation_completed": True}
        standard_reasons = []
        exploratory_reasons = []
        reasons = []
        gate_version = "user_policy_v1"
    elif mode == "auto" and recommendation == "skip":
        decision = "strategy_declined"
        active_checks = {"strategy_recommendation": False}
        standard_reasons = diagnostic_standard_reasons
        exploratory_reasons = diagnostic_exploratory_reasons
        reasons = ["Strategy Agent predicts insufficient transferable diversity"]
        gate_version = "strategy_evidence_hybrid_v1"
    elif (mode == "auto" and recommendation == "collaborate"
          and standard_checks["accuracy_gap"]):
        decision = "strategy_recommended"
        active_checks = {
            "strategy_recommendation": True,
            "accuracy_gap": standard_checks["accuracy_gap"],
            "measured_representation_diversity": representation_high,
        }
        standard_reasons = diagnostic_standard_reasons
        exploratory_reasons = diagnostic_exploratory_reasons
        reasons = []
        gate_version = "strategy_evidence_hybrid_v1"
    elif gate_enabled:
        if all(standard_checks.values()):
            decision = "standard_distillation"
        elif all(exploratory_checks.values()):
            decision = "exploratory_distillation"
        else:
            decision = "reject"
        active_checks = (
            standard_checks if decision == "standard_distillation"
            else exploratory_checks)
        standard_reasons = diagnostic_standard_reasons
        exploratory_reasons = diagnostic_exploratory_reasons
        reasons = (
            [] if decision != "reject"
            else sorted(set(standard_reasons + exploratory_reasons)))
        gate_version = "representation_hybrid_v3_relaxed"
    else:
        decision = "unconditional_distillation"
        active_checks = {"independent_evaluation_completed": True}
        standard_reasons = []
        exploratory_reasons = []
        reasons = []
        gate_version = "unconditional_soft_distillation_v1"
    return {
        "gate_version": gate_version,
        "gate_disabled": not gate_enabled,
        "admitted": decision not in {
            "reject", "user_disabled", "strategy_declined"},
        "decision": decision,
        "user_mode": mode,
        "strategy_recommendation": strategy_recommendation,
        "checks": active_checks,
        "standard_checks": standard_checks,
        "exploratory_checks": exploratory_checks,
        "standard_reasons": standard_reasons,
        "exploratory_reasons": exploratory_reasons,
        "reasons": reasons,
        "diagnostic_standard_reasons": diagnostic_standard_reasons,
        "diagnostic_exploratory_reasons": diagnostic_exploratory_reasons,
        "metrics": {
            "accuracy_gap": accuracy_gap,
            "signed_accuracy_gap": signed_accuracy_gap,
            "disagreement": disagreement,
            "oracle_gain": oracle_gain,
            "champion_only_correct": champion_only,
            "challenger_only_correct": challenger_only,
            "kl_divergence": kl_divergence,
            "js_divergence": js_divergence,
            "feature_cka": diversity.get("feature_cka"),
            "feature_distance": feature_distance,
            "feature_gate_available": feature_distance is not None,
            "representation_minimum": representation_minimum,
            "representation_history_ready": enough_history,
            "representation_gate_source": representation_gate_source,
            "kl_percentile": kl_percentile,
            "js_percentile": js_percentile,
            "output_divergence_percentile": output_percentile,
            "feature_distance_percentile": feature_percentile,
            "representation_score": representation_score,
            "representation_adaptive": representation_adaptive,
        },
    }


def estimate_optuna_trial_budget(search_space, requested=0):
    """Return one total study budget scaled to the active search schema."""
    if not search_space:
        return 1
    requested = int(requested or 0)
    if requested > 0:
        return requested
    effective_dimensions = 0.0
    for distribution in search_space.values():
        choices = getattr(distribution, "choices", None)
        if choices:
            effective_dimensions += 1.0 + min(2.0, math.log2(len(choices)))
        else:
            effective_dimensions += 1.0
    return min(40, max(12, math.ceil(12 + 4 * effective_dimensions)))


def select_champion_candidate(
        champion, independent_challenger, distilled_challenger=None,
        minimum_improvement=0.0, direction="maximize"):
    """Select the best reproducible single-model checkpoint."""
    winner = champion
    winner_label = "champion"
    reason = "no challenger candidate exceeded the incumbent"
    minimum = float(minimum_improvement)
    if compare_candidates(independent_challenger, winner, minimum, direction):
        winner = independent_challenger
        winner_label = "independent_challenger"
        reason = "independent challenger exceeded champion"
    distilled_eligible = (
        distilled_challenger is not None
        and distilled_challenger.get("promotion_eligible", True))
    if (distilled_eligible
            and compare_candidates(distilled_challenger, winner, minimum, direction)):
        winner = distilled_challenger
        winner_label = "distilled_challenger"
        reason = "the best soft distillation trial produced the best single model"
    elif (distilled_challenger is not None
          and not distilled_eligible
          and winner_label == "champion"):
        reason = (
            "distilled candidate was considered but failed the best-trial "
            "gain requirement")
    return winner, winner_label, reason



class ChampionChallengerOrchestrator:
    """Train one challenger, distill it, and preserve the incumbent."""

    def __init__(
            self, base_args, strategy_loader=None, memory=None, stage1_trials=20,
            collaboration_epochs=30, thresholds=None, task=None):
        self.base_args = base_args
        self.strategy_loader = strategy_loader
        self.memory = memory or ResearchMemory()
        self.stage1_trials = int(stage1_trials)
        self.collaboration_epochs = int(collaboration_epochs)
        self.thresholds = thresholds or AdmissionThresholds()
        self.device = torch.device(base_args.device)
        if task is None:
            from tasks.registry import get_task
            task = get_task(getattr(base_args, "task_plugin", "image_classification"))
        self.task = task

    def _supports_distillation(self):
        """A task without a distillation adapter compares directly on the
        primary metric (no logits-based diversity/admission/collaboration)."""
        return bool(self.task.distillation_adapters())

    @staticmethod
    def _parameter_tags(args):
        groups = {
            "optimizer": "optimizer", "blr": "optimizer",
            "sar_rotation": "augmentation", "sar_vflip": "augmentation",
            "sar_intensity": "augmentation", "sar_blur_p": "augmentation",
            "speckle_noise": "augmentation", "reprob": "augmentation",
            "mixup": "augmentation", "cutmix": "augmentation",
            "warmup_epochs": "schedule", "focal_loss_gamma": "loss",
            "smoothing": "loss", "weight_decay": "regularization",
            "drop_path": "regularization",
        }
        return tuple(
            f"{groups.get(name, 'parameter')}:{name}" for name in args)

    def _strategy_from_proposal(self, proposal):
        tags = tuple(sorted(
            set(infer_method_tags(proposal.method_name))
            | set(self._parameter_tags(proposal.args))))
        return StrategySpec(
            name=f"{proposal.method_name}__challenger_{proposal.fingerprint}",
            method_name=proposal.method_name,
            tags=tags,
            args=dict(proposal.args),
            hypothesis=proposal.hypothesis,
            rationale=proposal.rationale,
            expected_strengths=tuple(proposal.expected_strengths),
            risks=tuple(proposal.risks),
            search_space=dict(proposal.search_space or {}),
            study_key=proposal.study_key,
            proposal_metadata={
                "source": "coding_agent_manifest",
                "role": "challenger",
                "manifest_path": proposal.manifest_path,
                "fingerprint": proposal.fingerprint,
                "hypothesis_id": proposal.hypothesis_id,
                "hypothesis_fingerprint": proposal.hypothesis_fingerprint,
                "mechanism_key": proposal.mechanism_key,
                "study_key": proposal.study_key,
                "search_space_schema": proposal.search_space_schema,
                "research": proposal.research_metadata or {},
                "rationale": proposal.rationale,
                "components": proposal.components,
                "subspaces": proposal.subspaces,
                "task": proposal.task_metadata or {},
                "expected_strengths": list(proposal.expected_strengths),
                "risks": list(proposal.risks),
                "implementation_ids": proposal.implementation_ids,
            },
        )

    def load_challenger(self):
        if self.strategy_loader is None:
            raise ValueError("AutoResearch rounds require a challenger manifest")
        proposal = self.strategy_loader.get()
        if proposal.fingerprint in self.memory.evaluated_fingerprints():
            raise CompositeProposalError(
                f"Strategy fingerprint was already evaluated: "
                f"{proposal.fingerprint}")
        return self._strategy_from_proposal(proposal)

    def _candidate_record(
            self, strategy, params, accuracy, checkpoint, source):
        return {
            "strategy": strategy.name,
            "method": strategy.method_name,
            "tags": list(strategy.tags),
            "args": dict(strategy.args),
            "params": dict(params),
            "accuracy": float(accuracy),
            "metric": report_from_args(accuracy, self.base_args).as_dict(),
            "checkpoint": checkpoint,
            "proposal": dict(strategy.proposal_metadata),
            "source": source,
        }

    def _strategy_from_champion(self, champion):
        return StrategySpec(
            name=champion["strategy"],
            method_name=champion["method"],
            tags=tuple(champion.get("tags", ())),
            args=dict(champion.get("args", {})),
            proposal_metadata=dict(champion.get("proposal", {})),
        )

    def run_fixed_baseline(self, round_idx):
        from trainer.optuna_objective import run_fixed_training

        args = build_baseline_args(self.base_args)
        checkpoint_dir = os.path.join(
            str(self._round_directory(round_idx)), "baseline")
        result = run_fixed_training(
            args, checkpoint_dir, "sar_rsi_hivit_last6_best.pth")
        strategy = StrategySpec(
            name="sar_rsi_hivit_last6_baseline",
            method_name="hivit_last_n",
            tags=("baseline", "model:hivit", "train_scope:last6"),
            args=baseline_parameters(args),
            hypothesis=(
                "The active protocol's baseline scope tunes a fixed subset of "
                "the backbone under the task's supervision signal."),
            rationale=(
                "Round 0 reproduces the protocol's fixed baseline before "
                "AutoResearch proposes new mechanisms."),
            proposal_metadata={
                "source": "fixed_baseline",
                "role": "initial_champion",
                "fingerprint": baseline_fingerprint(args),
            },
        )
        candidate = self._candidate_record(
            strategy, baseline_parameters(args), result["accuracy"],
            result["checkpoint"], "fixed_baseline")
        candidate["best_epoch"] = result["best_epoch"]
        candidate["per_class_accuracy"] = result["per_class_accuracy"]
        candidate["per_class_totals"] = result["per_class_totals"]
        return candidate, {
            "model": args.model,
            "finetune_method": args.finetune_method,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "input_size": args.input_size,
            "tail_blocks": args.hivit_tail_blocks,
            "train_transform": "Gray-CenterCrop(128)-Resize(224)-ToTensor-Repeat3",
            "eval_transform": "Gray-CenterCrop(128)-Resize(224)-ToTensor-Repeat3",
            "precision": "fp32",
            "optuna": False,
            "manifest_consumed": False,
        }

    def run_stage1(self, strategy, round_idx):
        from trainer.optuna_objective import run_fixed_training, run_optuna_study

        print(f"\n--- Independent challenger search: {strategy.name} ---")
        args = apply_strategy_to_args(self.base_args, strategy)
        checkpoint_dir = os.path.join(
            str(self._round_directory(round_idx)), "independent")
        if "lr" not in strategy.args:
            # AutoResearch owns BLR; the fixed project LR is baseline-only.
            args.lr = None

        if not strategy.search_space:
            print("Search space is empty; running the fixed candidate once.")
            args.mode = "manual"
            result = run_fixed_training(
                args, checkpoint_dir, "fixed_candidate_best.pth")
            params = dict(strategy.args)
            if params.get("lr") is None:
                params["lr"] = (
                    params.get("blr", args.blr)
                    * args.batch_size * args.accum_iter / 256)
            return params, float(result["accuracy"]), result["checkpoint"]

        args.mode = "optuna"
        args.n_trials = estimate_optuna_trial_budget(
            strategy.search_space, self.stage1_trials)
        args.n_trials_is_total = True
        args.sampler = "tpe"
        context_key = build_study_context_key(strategy, args)
        args.study_name = f"challenger_{context_key}"
        args.study_schema_hash = context_key
        args.save_trial_checkpoints = True
        args.trial_checkpoint_dir = checkpoint_dir
        print(f"Total Optuna budget: {args.n_trials} trials")
        study = run_optuna_study(args)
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
                * args.batch_size * args.accum_iter / 256)
        return params, float(study.best_trial.value), checkpoint

    def _validation_loader(self):
        from util.datasets_for_tune import build_dataset_for_protocol

        dataset = build_dataset_for_protocol(
            is_train=False, args=self.base_args)
        return torch.utils.data.DataLoader(
            dataset,
            sampler=torch.utils.data.SequentialSampler(dataset),
            batch_size=self.base_args.batch_size,
            num_workers=self.base_args.num_workers,
            pin_memory=self.base_args.pin_mem,
            drop_last=False,
        )

    def _collaboration_loader(
            self, champion_strategy, champion_params,
            challenger_strategy, challenger_params):
        from util.datasets_for_tune import build_dataset_for_protocol

        champion_args = merge_params_to_args(
            apply_strategy_to_args(self.base_args, champion_strategy),
            champion_params)
        challenger_args = merge_params_to_args(
            apply_strategy_to_args(self.base_args, challenger_strategy),
            challenger_params)
        champion_dataset = build_dataset_for_protocol(
            is_train=True, args=champion_args)
        challenger_dataset = build_dataset_for_protocol(
            is_train=True, args=challenger_args)
        paired = PairedViewDataset(champion_dataset, challenger_dataset)
        return torch.utils.data.DataLoader(
            paired,
            sampler=torch.utils.data.RandomSampler(paired),
            batch_size=self.base_args.batch_size,
            num_workers=self.base_args.num_workers,
            pin_memory=self.base_args.pin_mem,
            drop_last=False,
        )

    def _round_directory(self, round_idx):
        return str(experiment_directory_from_args(self.base_args, round_idx))

    def _write_round_artifacts(self, round_idx, entry):
        directory = self._round_directory(round_idx)
        os.makedirs(directory, exist_ok=True)
        summary_path = os.path.join(directory, "round_summary.json")
        with open(summary_path, "w", encoding="utf-8") as stream:
            json.dump(entry, stream, indent=2, ensure_ascii=False, default=str)
        analysis_path = write_round_analysis(
            entry, directory, self.memory.filepath)
        if entry.get("admission") is not None:
            collaboration_dir = os.path.join(directory, "collaboration")
            os.makedirs(collaboration_dir, exist_ok=True)
            with open(os.path.join(
                    collaboration_dir, "decision.yaml"), "w", encoding="utf-8") as stream:
                yaml.safe_dump(entry["admission"], stream, sort_keys=False,
                               allow_unicode=True)
        return summary_path, analysis_path

    def run_round(self):
        round_idx = self.memory.get_next_round_idx()
        champion = self.memory.get_champion()
        if round_idx == 0:
            if champion is not None:
                raise RuntimeError("Round 0 cannot run with an existing champion")
            try:
                baseline, configuration = self.run_fixed_baseline(round_idx)
            except Exception as exc:
                if misc.is_main_process():
                    self.memory.record_failure(
                        round_idx, "fixed_baseline", None, exc)
                raise
            entry = None
            if misc.is_main_process():
                # Round bookkeeping is owned by rank 0: memory._save uses a
                # shared .tmp path and non-deterministic timestamps, so every
                # rank writing would race and diverge.
                entry = self.memory.record_round({
                    "round_idx": round_idx,
                    "status": "bootstrapped",
                    "champion_before": None,
                    "challenger": baseline,
                    "baseline_configuration": configuration,
                    "admission": None,
                    "independent_pair": None,
                    "collaboration": None,
                    "selection": {
                        "winner": "sar_rsi_hivit_last6_baseline",
                        "reason": "fixed protocol round-0 baseline initializes champion",
                    },
                })
                self.memory.promote(
                    baseline, round_idx, "fixed SAR-RSI HiViT last-6 baseline")
                summary, analysis = self._write_round_artifacts(
                    round_idx, entry)
                entry["summary"] = summary
                entry["analysis"] = analysis
            return entry

        if champion is None:
            raise RuntimeError(
                "Research memory has completed rounds but no champion")
        challenger_strategy = self.load_challenger()
        challenger_metadata = {
            "strategy": challenger_strategy.name,
            "method": challenger_strategy.method_name,
            "proposal": challenger_strategy.proposal_metadata,
        }
        try:
            params, baseline_acc, checkpoint = self.run_stage1(
                challenger_strategy, round_idx)
        except Exception as exc:
            if misc.is_main_process():
                self.memory.record_failure(
                    round_idx, "challenger_search", challenger_metadata, exc)
            raise

        challenger = self._candidate_record(
            challenger_strategy, params, baseline_acc, checkpoint,
            "independent")

        champion_strategy = self._strategy_from_champion(champion)
        champion_before = copy.deepcopy(champion)
        collaboration = None
        distilled = None
        trainer = None
        if (self._supports_distillation()
                and getattr(self.base_args, "collaboration_mode", "auto") != "never"):
            validation_loader = self._validation_loader()
            trainer, independent, diversity, admission = self.task.evaluate_pair(
                self.base_args, champion, challenger, validation_loader, self.device,
                self.thresholds, self.memory.get_all_rounds())
            max_collaboration_rounds = int(getattr(
                self.base_args, "max_collaboration_rounds", -1))
            completed_collaborations = sum(
                1 for previous in self.memory.get_all_rounds()
                if previous.get("collaboration") is not None)
            if (max_collaboration_rounds >= 0
                    and completed_collaborations >= max_collaboration_rounds):
                admission = {
                    **admission,
                    "admitted": False,
                    "decision": "collaboration_budget_exhausted",
                    "reasons": [
                        "TaskSpec maximum collaboration rounds reached"],
                    "collaboration_rounds_used": completed_collaborations,
                    "collaboration_rounds_limit": max_collaboration_rounds,
                }
            challenger["accuracy"] = independent["challenger_acc"]
            challenger["metric"] = report_from_args(
                independent["challenger_acc"], self.base_args).as_dict()
        else:
            # Tasks without a distillation adapter compare the two single
            # models directly on the primary metric.
            independent = {
                "champion_acc": float(champion["accuracy"]),
                "challenger_acc": float(challenger["accuracy"]),
                "comparison": "direct_primary_metric_without_transfer",
            }
            diversity = {
                "kl_divergence": None, "js_divergence": None,
                "js_temperature": None, "feature_cka": None,
                "feature_layer_a": None, "feature_layer_b": None,
                "metric_protocol": None, "feature_distance": None,
                "disagreement": {}, "oracle_accuracy": None,
                "oracle_gain": None, "per_class_acc_a": [],
                "per_class_acc_b": [], "kt_matrix": {},
            }
            admission = {
                "gate_version": "no_distillation_adapter_v1",
                "gate_disabled": True,
                "admitted": False,
                "decision": ("user_disabled" if getattr(self.base_args, "collaboration_mode", "auto") == "never" else "no_distillation"),
                "checks": {}, "standard_checks": {}, "exploratory_checks": {},
                "standard_reasons": [], "exploratory_reasons": [],
                "reasons": [("implicit stream disabled" if getattr(self.base_args, "collaboration_mode", "auto") == "never" else "task provides no distillation adapter")],
                "metrics": {},
            }
        from engine.stream_policy import assert_required_transfer
        assert_required_transfer(getattr(self.base_args, "resolved_config", {}), admission)
        if admission["admitted"] and self.collaboration_epochs > 0:
            train_loader = self._collaboration_loader(
                champion_strategy, champion["params"],
                challenger_strategy, challenger["params"])
            collaboration_trials = int(getattr(
                self.base_args, "collab_trials", 6))
            if collaboration_trials > 0:
                del trainer
                trainer = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                collaboration, distilled_path = run_collaboration_search(
                    self.base_args, champion, challenger,
                    train_loader, validation_loader, self.device,
                    round_idx, self.collaboration_epochs,
                    independent["challenger_acc"])
            else:
                collaboration = trainer.train(
                    train_loader, validation_loader,
                    num_epochs=self.collaboration_epochs,
                    eval_every=getattr(self.base_args, "eval_every", 30))
                collaboration["promotion_eligible"] = True
                collaboration["hyperparameter_search"] = {
                    "enabled": False,
                    "reason": "collab_trials <= 0",
                    "selected": {
                        "distill_weight": collaboration["distill_weight"],
                        "temperature": collaboration["distill_temperature"],
                        "promotion_eligible": True,
                    },
                }
                distilled_path = os.path.join(
                    str(self._round_directory(round_idx)),
                    "challenger_distilled_best.pth")
                trainer.save_challenger(
                    distilled_path, metadata={
                        "round_idx": round_idx,
                        "teacher": champion["strategy"],
                        "admission": admission,
                        "distillation_mode": collaboration.get(
                            "distillation_mode"),
                        "epochs_run": collaboration.get("epochs_run"),
                        "distill_weight": collaboration.get(
                            "distill_weight"),
                        "distill_temperature": collaboration.get(
                            "distill_temperature"),
                    })
            distilled = {
                **challenger,
                "accuracy": collaboration["challenger_acc"],
                "metric": report_from_args(
                    collaboration["challenger_acc"], self.base_args).as_dict(),
                "best_epoch": collaboration["best_epoch"],
                "checkpoint": distilled_path,
                "source": "teacher_to_challenger_soft_distillation",
                "promotion_eligible": collaboration.get(
                    "promotion_eligible", True),
                "distillation": {
                    "mode": collaboration["distillation_mode"],
                    "epochs_run": collaboration["epochs_run"],
                    "weight": collaboration["distill_weight"],
                    "temperature": collaboration["distill_temperature"],
                    "validation_mean_accuracy": collaboration.get(
                        "validation_mean_accuracy"),
                    "validation_std_accuracy": collaboration.get(
                        "validation_std_accuracy"),
                    "mean_gain_over_independent": collaboration.get(
                        "mean_gain_over_independent"),
                },
            }

        minimum = float(getattr(
            self.base_args, "champion_min_improvement", 0.0))
        winner, winner_label, reason = select_champion_candidate(
            champion, challenger, distilled, minimum,
            getattr(self.base_args, "metric_direction", "maximize"))

        round_status = (
            "collaborated" if collaboration is not None
            else "no_collaboration" if (not self._supports_distillation() or getattr(self.base_args, "collaboration_mode", "auto") == "never")
            else "collaboration_rejected")
        entry = None
        if misc.is_main_process():
            entry = self.memory.record_round({
                "round_idx": round_idx,
                "status": round_status,
                "champion_before": champion_before,
                "challenger": challenger,
                "admission": admission,
                "independent_pair": {
                    **independent,
                    "kl_divergence": diversity["kl_divergence"],
                    "js_divergence": diversity["js_divergence"],
                    "js_temperature": diversity["js_temperature"],
                    "feature_cka": diversity["feature_cka"],
                    "feature_layer_a": diversity.get("feature_layer_a"),
                    "feature_layer_b": diversity.get("feature_layer_b"),
                    "metric_protocol": diversity.get("metric_protocol"),
                    "feature_distance": diversity["feature_distance"],
                    "disagreement": diversity["disagreement"],
                    "oracle_accuracy": diversity["oracle_accuracy"],
                    "oracle_gain": diversity["oracle_gain"],
                    "per_class_acc_champion": diversity["per_class_acc_a"],
                    "per_class_acc_challenger": diversity["per_class_acc_b"],
                    "knowledge_transfer": diversity["kt_matrix"],
                },
                "collaboration": collaboration,
                "distilled_challenger": distilled,
                "selection": {
                    "winner": winner_label,
                    "reason": reason,
                    "candidates": {
                        "champion": champion["accuracy"],
                        "independent_challenger": challenger["accuracy"],
                        "distilled_challenger": (
                            distilled["accuracy"] if distilled else None),
                        "distilled_promotion_eligible": (
                            distilled.get("promotion_eligible", True)
                            if distilled else None),
                    },
                },
            })
            if winner_label != "champion":
                self.memory.promote(winner, round_idx, reason)
            summary, analysis = self._write_round_artifacts(round_idx, entry)
            entry["summary"] = summary
            entry["analysis"] = analysis
        if trainer is not None:
            del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return entry

    def run(self):
        print("\nCHAMPION-CHALLENGER RESEARCH")
        if self.memory.get_next_round_idx() == 0:
            print("Round 0: fixed protocol baseline (no manifest/search)")
        else:
            print(f"Manifest: {self.strategy_loader.source}")
            budget = (
                self.stage1_trials if self.stage1_trials > 0
                else "auto (12-40 by active search dimensions)")
            print(f"Independent Optuna total budget: {budget}")
        print(f"Collaboration epochs: {self.collaboration_epochs}")
        print(
            f"Collaboration Optuna trials/post-search reruns: "
            f"{getattr(self.base_args, 'collab_trials', 6)}/0")
        entry = self.run_round()
        if entry is None:
            # Follower rank: rank 0 owns round bookkeeping and reporting.
            return
        champion = self.memory.get_champion()
        print(f"\nRound {entry['round_idx']} status: {entry['status']}")
        print(
            f"Champion: {champion['strategy']} "
            f"({champion['accuracy']:.2f}%)")
        print(f"Checkpoint: {champion['checkpoint']}")
        progress = self.memory.get_strategy_progress()
        print(
            "Minimum strategy progress: "
            f"{progress['evaluated_unique']}/{progress['minimum_required']} "
            f"({progress['remaining']} remaining)")


def run_champion_challenger(args):
    manifest = getattr(args, "strategy_manifest", None)
    memory = ResearchMemory(
        getattr(args, "research_memory_file", "research_memory.json"))
    if getattr(args, "resolved_config", None):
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
    orchestrator = ChampionChallengerOrchestrator(
        base_args=args,
        strategy_loader=strategy_loader,
        memory=memory,
        stage1_trials=getattr(args, "research_trials", 0),
        collaboration_epochs=getattr(args, "collab_epochs", 30),
        thresholds=thresholds,
    )
    orchestrator.run()
