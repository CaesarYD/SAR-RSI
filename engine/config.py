"""Versioned experiment configuration for AutoResearch.

The old command-line defaults remain supported.  A config file is an explicit
and reproducible alternative: it is resolved before a run, hashed, and copied
to the artifact directory so that a resumed run cannot silently change its
dataset, checkpoint, or research policy.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping

import yaml

from util import misc


class ConfigError(ValueError):
    pass


_VARIABLE = re.compile(r"\$\{([A-Za-z0-9_.-]+)\}")


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict:
    result = copy.deepcopy(dict(base))
    for key, value in override.items():
        if (isinstance(value, Mapping)
                and isinstance(result.get(key), Mapping)):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _load_file(path: Path, chain: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in chain:
        readable = " -> ".join(str(item) for item in (*chain, path))
        raise ConfigError(f"Cyclic config include: {readable}")
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML config {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigError(f"Config root must be a mapping: {path}")
    includes = raw.pop("includes", [])
    if isinstance(includes, (str, Path)):
        includes = [includes]
    if not isinstance(includes, list):
        raise ConfigError("includes must be a path or a list of paths")
    merged: dict = {}
    for include in includes:
        include_path = (path.parent / str(include)).resolve()
        merged = _deep_merge(merged, _load_file(include_path, (*chain, path)))
    return _deep_merge(merged, raw)


def _lookup(payload: Mapping[str, Any], dotted: str) -> Any:
    current: Any = payload
    for part in dotted.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise ConfigError(f"Unknown interpolation variable: {dotted}")
        current = current[part]
    return current


def _interpolate(value: Any, root: Mapping[str, Any]) -> Any:
    if isinstance(value, Mapping):
        return {key: _interpolate(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [_interpolate(item, root) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match):
        resolved = _lookup(root, match.group(1))
        if isinstance(resolved, (dict, list)):
            raise ConfigError(
                f"Interpolation value must be scalar: {match.group(1)}")
        return str(resolved)

    return _VARIABLE.sub(replace, value)


def _set_dotted(payload: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    if not all(parts):
        raise ConfigError(f"Invalid override key: {dotted!r}")
    current = payload
    for part in parts[:-1]:
        existing = current.get(part)
        if existing is None:
            existing = {}
            current[part] = existing
        if not isinstance(existing, dict):
            raise ConfigError(f"Cannot set nested key below scalar {part!r}")
        current = existing
    current[parts[-1]] = value


def _parse_override(item: str) -> tuple[str, Any]:
    if "=" not in item:
        raise ConfigError("--set must use dotted.path=value")
    key, text = item.split("=", 1)
    try:
        value = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid --set value for {key!r}: {exc}") from exc
    return key.strip(), value


def config_hash(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_experiment_config(path: str | os.PathLike[str], overrides=()) -> dict:
    """Load includes, apply explicit overrides, interpolate, and validate."""
    payload = _load_file(Path(path))
    for item in overrides or ():
        key, value = _parse_override(str(item))
        _set_dotted(payload, key, value)
    # A few iterations permit paths to reference another interpolated path,
    # while rejecting accidental unresolved interpolation cycles.
    for _ in range(8):
        resolved = _interpolate(payload, payload)
        if resolved == payload:
            break
        payload = resolved
    else:
        raise ConfigError("Config interpolation did not converge")
    if int(payload.get("schema_version", 1)) != 1:
        raise ConfigError("Only config schema_version: 1 is supported")
    task = payload.get("task") or {}
    if not isinstance(task, Mapping) or not str(task.get("plugin", "")).strip():
        raise ConfigError("task.plugin is required")
    artifacts = payload.get("artifacts") or {}
    if artifacts and not isinstance(artifacts, Mapping):
        raise ConfigError("artifacts must be a mapping")
    payload["protocol_hash"] = config_hash(payload)
    payload["config_source"] = str(Path(path).resolve())
    return payload


_ARGUMENT_MAP = {
    "task.plugin": "task_plugin",
    "model.name": "model",
    "model.input_size": "input_size",
    "model.num_classes": "nb_classes",
    "dataset.num_classes": "nb_classes",
    "dataset.name": "dataset_name",
    "dataset.root": "data_path",
    "dataset.sampling_protocol": "sampling_protocol",
    "dataset.num_shots": "num_shots",
    "dataset.percent": "percent",
    "dataset.seed": "seed",
    "dataset.sampling_seed": "sampling_seed",
    "runtime.seed": "seed",
    "dataset.train_val_split": "train_val_split",
    "assets.pretrained.path": "finetune",
    "runtime.device": "device",
    "runtime.amp": "amp",
    "runtime.num_workers": "num_workers",
    "training.batch_size": "batch_size",
    "training.epochs": "epochs",
    "training.lr": "lr",
    "training.blr": "blr",
    "training.amp": "amp",
    "training.weight_decay": "weight_decay",
    "training.warmup_epochs": "warmup_epochs",
    "training.warmup_type": "warmup_type",
    "training.warmup_lr": "warmup_lr",
    "training.min_lr": "min_lr",
    "training.layer_decay": "layer_decay",
    "training.optimizer": "optimizer",
    "training.adam_beta1": "adam_beta1",
    "training.adam_beta2": "adam_beta2",
    "training.clip_grad": "clip_grad",
    "training.accum_iter": "accum_iter",
    "training.optimization_strategy": "optimization_strategy",
    "training.multistep_milestones": "multistep_milestones",
    "training.multistep_gamma": "multistep_gamma",
    "training.augmentation_strategy": "augmentation_strategy",
    "model.drop_path": "drop_path",
    "research.validation_source": "research_validation_source",
    "research.challenger_trials": "research_trials",
    "research.collaboration_trials": "collab_trials",
    "research.collaboration_epochs": "collab_epochs",
    "research.collaboration_weight": "collab_distill_weight",
    "research.collaboration_temperature": "collab_temperature",
    "collaboration.alpha_choices": "collab_alpha_choices",
    "collaboration.temperature_choices": "collab_temperature_choices",
    "research.collaboration_mode": "collaboration_mode",
    "research.max_collaboration_rounds": "max_collaboration_rounds",
    "research.admission.enabled": "enable_collaboration_gate",
    "research.admission.max_accuracy_gap": "admission_max_accuracy_gap",
    "research.admission.min_oracle_gain": "admission_min_oracle_gain",
    "research.admission.min_bidirectional_count": "admission_min_bidirectional_count",
    "research.admission.min_kl_divergence": "admission_min_kl_divergence",
    "research.admission.min_js_divergence": "admission_min_js_divergence",
    "research.admission.min_feature_distance": "admission_min_feature_distance",
    "research.admission.representation_quantile": "admission_representation_quantile",
    "research.admission.min_representation_history": "admission_min_representation_history",
    "task.detection_head": "detection_head",
    "dataset.ann_train": "detection_train_ann",
    "dataset.ann_val": "detection_val_ann",
    "dataset.img_dir": "detection_img_dir",
    "dataset.category_ids": "detection_category_ids",
    "model.patch_size": "det_patch_size",
    "model.window_size": "det_window_size",
    "training.min_size": "det_min_size",
    "training.max_size": "det_max_size",
    "training.eval_every": "eval_every",
    "evaluation.primary_metric": "primary_metric",
    "evaluation.direction": "metric_direction",
    "evaluation.scale": "metric_scale",
    "artifacts.root": "research_artifact_dir",
    "artifacts.layout": "artifact_layout",
    "artifacts.output_dir": "output_dir",
    "artifacts.results_file": "results_file",
    "artifacts.optuna_storage": "optuna_storage",
}


def _maybe_lookup(payload: Mapping[str, Any], dotted: str):
    try:
        return _lookup(payload, dotted)
    except ConfigError:
        return None


def apply_experiment_config(args, config: Mapping[str, Any]):
    """Apply declared config values to an argparse namespace.

    CLI options parsed after ``--config`` are intentionally not guessed here;
    use ``--set`` for auditable config overrides instead.
    """
    for source, target in _ARGUMENT_MAP.items():
        if source == "task.detection_head":
            continue
        value = _maybe_lookup(config, source)
        if value is not None:
            setattr(args, target, value)
    detection_head = _maybe_lookup(config, "task.detection_head")
    if detection_head is not None:
        if isinstance(detection_head, Mapping):
            identifier = detection_head.get("id")
            parameters = detection_head.get("parameters") or {}
            if not identifier or not isinstance(parameters, Mapping):
                raise ConfigError(
                    "task.detection_head requires id and a parameters mapping")
            setattr(args, "detection_head", str(identifier))
            setattr(args, "detection_head_params", copy.deepcopy(dict(parameters)))
            from tasks.detection.heads import (
                DETECTION_HEAD_TO_CLASS,
                configure_detection_head_search_space,
            )
            head_cls = DETECTION_HEAD_TO_CLASS.get(str(identifier))
            if head_cls is None:
                raise ConfigError(f"Unknown detection head {identifier!r}")
            required = set(head_cls.required_parameters())
            missing = sorted(required.difference(parameters))
            unknown = sorted(set(parameters).difference(head_cls.get_parameter_specs()))
            if missing or unknown:
                details = []
                if missing:
                    details.append(f"missing required parameters {missing}")
                if unknown:
                    details.append(f"unknown parameters {unknown}")
                raise ConfigError(
                    "task.detection_head.parameters is invalid: "
                    + "; ".join(details))
            configure_detection_head_search_space(
                str(identifier), detection_head.get("search_space") or {})
        else:
            setattr(args, "detection_head", str(detection_head))
    # Detection train-subset sampling mirrors the classification percent
    # protocol but must not inherit the classification --percent default.
    percent = _maybe_lookup(config, "dataset.percent")
    if percent is not None:
        setattr(args, "detection_train_percent", float(percent))
    # Detection resolves its training transform through the augmentation
    # strategy; the classification CLI default is never valid for detection.
    if (getattr(args, "task_plugin", None) == "object_detection"
            and getattr(args, "augmentation_strategy", None)
            == "sar_rsi_mstar"):
        args.augmentation_strategy = "ssdd_det"
    root = getattr(args, "research_artifact_dir", None)
    if root:
        artifacts = config.get("artifacts") or {}
        setattr(args, "research_memory_file", artifacts.get(
            "research_memory_file", str(Path(root) / "research_memory.json")))
        setattr(args, "results_file", artifacts.get(
            "results_file", str(Path(root) / "results.tsv")))
        setattr(args, "optuna_storage", artifacts.get(
            "optuna_storage", f"sqlite:///{Path(root) / 'optuna.db'}"))
    setattr(args, "resolved_config", copy.deepcopy(dict(config)))
    setattr(args, "protocol_hash", config["protocol_hash"])
    setattr(args, "baseline_config", copy.deepcopy(config.get("baseline") or {}))
    setattr(args, "research_policy", research_policy_from_config(config))
    return args


def research_policy_from_config(config: Mapping[str, Any]) -> dict:
    research = config.get("research") or {}
    saturation = research.get("evidence_saturation") or {}
    policy = {
        "target_mechanism_hypotheses": int(research.get(
            "target_mechanism_hypotheses", 12)),
        "early_stop_minimum_hypotheses": int(saturation.get(
            "min_hypotheses", 8)),
        "plateau_rounds": int(saturation.get("plateau_rounds", 5)),
        "meaningful_gain_pp": float(research.get("meaningful_gain_pp", 0.2)),
        "family_window_rounds": int(research.get("family_window_rounds", 5)),
        "family_max_in_window": int(research.get("family_max_in_window", 3)),
        "family_cooldown_rounds": int(research.get("family_cooldown_rounds", 3)),
    }
    for key in (
            "min_completed_challenger_rounds", "max_completed_challenger_rounds",
            "target_gain_over_baseline", "meaningful_gain", "plateau_patience",
            "max_failures", "collaboration_mode", "max_collaboration_rounds"):
        if key in research:
            policy[key] = research[key]
    return policy


def persist_resolved_config(args) -> None:
    """Persist a config once per artifact root and reject silent mutation."""
    if not misc.is_main_process():
        # Under torchrun every rank calls this; rank 0 owns the artifact root.
        return
    config = getattr(args, "resolved_config", None)
    root = getattr(args, "research_artifact_dir", None)
    if not config or not root:
        return
    path = Path(root) / "resolved_config.yaml"
    expected = str(config["protocol_hash"])
    if path.exists():
        existing = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        existing_hash = existing.get("protocol_hash")
        if existing_hash and existing_hash != expected:
            raise ConfigError(
                "Artifact root already belongs to a different protocol_hash; "
                "choose a new artifacts.root for this dataset/model/policy")
        return
    existing_evidence = [
        Path(root) / name for name in ("state.json", "research_memory.json", "optuna.db")]
    if any(item.exists() for item in existing_evidence):
        # ``autoresearch_state.py start`` writes state.json (carrying the
        # protocol_hash) before the first training run persists the config.
        # Accept that when the recorded hash matches the current config;
        # anything else (research_memory/optuna from a prior protocol, or a
        # mismatched state.json) still refuses the root.
        state_path = Path(root) / "state.json"
        state_only = (
            state_path.exists()
            and not (Path(root) / "research_memory.json").exists()
            and not (Path(root) / "optuna.db").exists())
        if state_only:
            recorded = json.loads(
                state_path.read_text(encoding="utf-8")).get("protocol_hash")
            if recorded != expected:
                raise ConfigError(
                    "state.json records a different protocol_hash; choose a "
                    "new artifacts.root for this dataset/model/policy")
        else:
            raise ConfigError(
                "Artifact root contains legacy research evidence but no "
                "resolved configuration. Choose a new artifacts.root rather "
                "than binding a new protocol to old state.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(dict(config), sort_keys=False,
                                   allow_unicode=True), encoding="utf-8")
