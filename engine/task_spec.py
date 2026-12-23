"""User-owned TaskSpec/BaselineSpec loading and protocol compilation."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import yaml

from engine.agent_contracts import contract_snapshot, missing_contracts
from engine.config import config_hash, load_experiment_config
from engine.dataset_registry import YamlDatasetRegistry
from engine.stream_policy import validate_stream_policy


class TaskSpecError(ValueError):
    pass


def _yaml_mapping(path: Path, label: str) -> dict:
    if not path.is_file():
        raise TaskSpecError(f"{label} not found: {path}")
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise TaskSpecError(f"Invalid {label} YAML {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise TaskSpecError(f"{label} root must be a mapping: {path}")
    return dict(payload)


def canonical_hash(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_baseline_spec(path: str | Path) -> dict:
    path = Path(path).resolve()
    payload = _yaml_mapping(path, "BaselineSpec")
    if int(payload.get("schema_version", 1)) != 1:
        raise TaskSpecError("Only BaselineSpec schema_version 1 is supported")
    baseline = payload.get("baseline")
    if not isinstance(baseline, Mapping) or not baseline:
        raise TaskSpecError("BaselineSpec requires a non-empty baseline mapping")
    baseline = copy.deepcopy(dict(baseline))
    required = {"id", "mode", "model", "finetune_method", "epochs", "batch_size", "lr"}
    missing = sorted(required - set(baseline))
    if missing:
        raise TaskSpecError(f"BaselineSpec is missing: {missing}")
    if baseline["mode"] not in {"train_from_pretrained", "train_from_scratch", "reuse_frozen_checkpoint"}:
        raise TaskSpecError("Unknown baseline.mode")
    return {"schema_version": 1, "baseline": baseline,
            "baseline_hash": canonical_hash(baseline), "source": str(path)}


def load_task_spec(path: str | Path) -> dict:
    path = Path(path).resolve()
    payload = _yaml_mapping(path, "TaskSpec")
    if int(payload.get("schema_version", 1)) != 1:
        raise TaskSpecError("Only TaskSpec schema_version 1 is supported")
    required = {"name", "objective", "experiment_profile", "baseline_file",
                "dataset", "metric", "stopping", "collaboration", "compute", "artifacts"}
    missing = sorted(required - set(payload))
    if missing:
        raise TaskSpecError(f"TaskSpec is missing: {missing}")
    dataset = payload["dataset"]
    if not isinstance(dataset, Mapping) or not dataset.get("id"):
        raise TaskSpecError("task_spec.dataset.id is required")
    metric = payload["metric"]
    if metric.get("direction") not in {"maximize", "minimize"}:
        raise TaskSpecError("metric.direction must be maximize or minimize")
    if metric.get("scale") not in {"fraction", "percentage", "raw"}:
        raise TaskSpecError("metric.scale must be fraction, percentage, or raw")
    stop = payload["stopping"]
    minimum = int(stop.get("min_completed_challenger_rounds", 0))
    maximum = int(stop.get("max_completed_challenger_rounds", 0))
    if minimum < 1 or maximum < minimum:
        raise TaskSpecError("stopping rounds must satisfy 1 <= min <= max")
    if int(stop.get("plateau_patience", 0)) < 1:
        raise TaskSpecError("stopping.plateau_patience must be positive")
    research_space = payload.get("research_space") or {}
    if not isinstance(research_space, Mapping):
        raise TaskSpecError("research_space must be a mapping")
    if research_space.get("saturation_action", "stop") not in {"stop", "expand"}:
        raise TaskSpecError("research_space.saturation_action must be stop or expand")
    if int(research_space.get("max_expansion_cycles", 0)) < 0:
        raise TaskSpecError("research_space.max_expansion_cycles must be non-negative")
    if int(research_space.get("max_families_per_expansion", 1)) < 1:
        raise TaskSpecError(
            "research_space.max_families_per_expansion must be positive")
    required_readouts = research_space.get("required_readouts", [])
    if not isinstance(required_readouts, list) or not all(
            isinstance(item, str) and item.strip() for item in required_readouts):
        raise TaskSpecError("research_space.required_readouts must be a string list")
    payload["research_space"] = {
        "saturation_action": research_space.get("saturation_action", "stop"),
        "max_expansion_cycles": int(research_space.get("max_expansion_cycles", 0)),
        "max_families_per_expansion": int(
            research_space.get("max_families_per_expansion", 1)),
        "require_controlled_contrast": bool(
            research_space.get("require_controlled_contrast", False)),
        "require_live_parameter_sources": bool(
            research_space.get("require_live_parameter_sources", False)),
        "required_readouts": list(required_readouts),
    }
    collaboration = payload["collaboration"]
    if collaboration.get("mode") not in {"always", "never", "auto"}:
        raise TaskSpecError("collaboration.mode must be always, never, or auto")
    if int(collaboration.get("max_collaboration_rounds", -1)) < 0:
        raise TaskSpecError("collaboration.max_collaboration_rounds must be non-negative")
    if collaboration.get("on_incompatible", "error") not in {"error", "skip"}:
        raise TaskSpecError("collaboration.on_incompatible must be error or skip")
    if int(collaboration.get("search_trials", 0)) < 0:
        raise TaskSpecError("collaboration.search_trials must be non-negative")
    if int(collaboration.get("training_epochs", 0)) < 0:
        raise TaskSpecError("collaboration.training_epochs must be non-negative")
    if collaboration.get("mode") == "always" and int(
            collaboration.get("training_epochs", 0)) < 1:
        raise TaskSpecError(
            "collaboration.mode always requires positive training_epochs")
    weight = float(collaboration.get("weight", 0.15))
    if not 0.0 <= weight <= 1.0:
        raise TaskSpecError("collaboration.weight must be in [0, 1]")
    compute = payload["compute"]
    total = int(compute.get("total_gpus", 0))
    per_trial = int(compute.get("gpus_per_trial", 0))
    parallel = int(compute.get("max_parallel_trials", 0))
    if total < 0 or per_trial < 0 or parallel < 1:
        raise TaskSpecError("Invalid GPU allocation in task_spec.compute")
    if per_trial > total and total != 0:
        raise TaskSpecError("compute.gpus_per_trial cannot exceed total_gpus")
    if parallel != 1:
        raise TaskSpecError(
            "The current safe runner supports max_parallel_trials: 1; use multiple GPUs per trial")
    if float(compute.get("max_gpu_hours", 0)) <= 0:
        raise TaskSpecError("compute.max_gpu_hours must be positive")
    if float(compute.get("job_timeout_minutes", 0)) <= 0:
        raise TaskSpecError("compute.job_timeout_minutes must be positive")
    validate_stream_policy(payload)
    payload["task_spec_hash"] = canonical_hash(payload)
    payload["source"] = str(path)
    return payload


def _resolve_relative(owner: Path, value: str) -> Path:
    candidate = Path(value)
    return candidate.resolve() if candidate.is_absolute() else (owner.parent / candidate).resolve()


def _first_existing(values) -> str | None:
    for value in values or ():
        path = Path(str(value)).expanduser()
        if path.is_file():
            return str(path.resolve())
    return None


def compile_task_spec(path: str | Path) -> tuple[dict, dict, dict]:
    """Return ``(task_spec, baseline_spec, resolved_profile)``.

    The resulting profile contains no includes and can be passed directly to
    ``run_experiment.py --config`` after it is persisted.
    """
    spec_path = Path(path).resolve()
    missing = missing_contracts()
    if missing:
        raise TaskSpecError(f"Required Agent/Skill contracts are missing: {missing}")
    spec = load_task_spec(spec_path)
    profile_path = _resolve_relative(spec_path, str(spec["experiment_profile"]))
    baseline_path = _resolve_relative(spec_path, str(spec["baseline_file"]))
    baseline_doc = load_baseline_spec(baseline_path)
    resolved = load_experiment_config(profile_path)
    resolved.pop("protocol_hash", None)
    resolved.pop("config_source", None)
    resolved["baseline"] = copy.deepcopy(baseline_doc["baseline"])

    registry_path = _resolve_relative(
        spec_path, str(spec["dataset"].get("registry", "../datasets/catalog.yaml")))
    dataset = YamlDatasetRegistry(registry_path).resolve(
        str(spec["dataset"]["id"]), spec["dataset"].get("preferred_root"))
    configured_task = str((resolved.get("task") or {}).get("plugin", ""))
    if dataset.task and dataset.task != configured_task:
        raise TaskSpecError(
            f"Dataset task {dataset.task!r} does not match profile task {configured_task!r}")
    resolved.setdefault("dataset", {})["name"] = dataset.dataset_id
    loader_root = dataset.root
    if configured_task == "image_classification" and (dataset.root / "TRAIN").is_dir():
        # Classification adapters resolve the logical dataset directory below
        # data_path (for example data_path/SOC), while the registry points to
        # the concrete directory so it can profile TRAIN/TEST directly.
        loader_root = dataset.root.parent
    resolved["dataset"]["root"] = str(loader_root)
    for key, relative_key in {
        "ann_train": "train_annotation", "ann_val": "validation_annotation",
        "img_dir": "image_dir",
    }.items():
        relative = spec["dataset"].get(relative_key, dataset.metadata.get(relative_key))
        if relative:
            resolved["dataset"][key] = str((dataset.root / str(relative)).resolve())

    baseline = resolved["baseline"]
    checkpoint = baseline.get("finetune") or _first_existing(
        baseline.pop("finetune_candidates", ()))
    if checkpoint:
        baseline["finetune"] = str(Path(str(checkpoint)).expanduser().resolve())
        resolved.setdefault("assets", {}).setdefault("pretrained", {})["path"] = baseline["finetune"]

    validation = dict(spec["dataset"].get("validation") or {})
    if validation.get("source"):
        resolved.setdefault("research", {})["validation_source"] = validation["source"]
    if validation.get("fraction") is not None:
        resolved["dataset"]["train_val_split"] = float(validation["fraction"])
    if spec["dataset"].get("sampling_seed") is not None:
        resolved["dataset"]["sampling_seed"] = int(spec["dataset"]["sampling_seed"])
    if spec["dataset"].get("seed") is not None:
        resolved["dataset"]["seed"] = int(spec["dataset"]["seed"])
    for key in ("num_shots", "sampling_protocol"):
        if key in spec["dataset"]:
            resolved["dataset"][key] = spec["dataset"][key]
    if spec["dataset"].get("train_fraction") is not None:
        fraction = float(spec["dataset"]["train_fraction"])
        if not 0 < fraction <= 1:
            raise TaskSpecError("dataset.train_fraction must be in (0, 1]")
        if fraction < 1:
            resolved["dataset"]["percent"] = fraction

    stop = spec["stopping"]
    research = resolved.setdefault("research", {})
    research.update({
        "min_completed_challenger_rounds": int(stop["min_completed_challenger_rounds"]),
        "max_completed_challenger_rounds": int(stop["max_completed_challenger_rounds"]),
        "target_gain_over_baseline": float(stop["target_gain_over_baseline"]),
        "meaningful_gain": float(stop["meaningful_gain"]),
        "plateau_patience": int(stop["plateau_patience"]),
        "max_failures": int(stop.get("max_failures", 3)),
        "collaboration_mode": spec["collaboration"]["mode"],
        "collaboration_trials": int(spec["collaboration"].get("search_trials", 0)),
        "collaboration_epochs": int(spec["collaboration"].get("training_epochs", 0)),
        "collaboration_weight": float(
            spec["collaboration"].get("weight", 0.15)),
        "max_collaboration_rounds": int(
            spec["collaboration"]["max_collaboration_rounds"]),
    })
    resolved["compute"] = copy.deepcopy(spec["compute"])
    resolved["collaboration"] = copy.deepcopy(spec["collaboration"])
    resolved["research_space"] = copy.deepcopy(spec["research_space"])
    resolved["ablation"] = copy.deepcopy(spec.get("ablation", {}))
    resolved.setdefault("research", {})["collaboration_temperature"] = float(
        spec["collaboration"].get("temperature", 3.0))
    if int(spec["compute"].get("total_gpus", 0)) == 0:
        resolved.setdefault("runtime", {})["device"] = "cpu"
    resolved.setdefault("evaluation", {}).update({
        "primary_metric": spec["metric"]["name"],
        "direction": spec["metric"]["direction"],
        "scale": spec["metric"]["scale"],
        "unit": spec["metric"].get("unit", ""),
    })
    resolved.setdefault("artifacts", {})["root"] = str(
        _resolve_relative(spec_path, str(spec["artifacts"]["root"])))
    resolved["artifacts"]["layout"] = "v2"
    resolved["artifacts"]["output_dir"] = str(
        Path(resolved["artifacts"]["root"]) / "worker_outputs")
    resolved["task_spec_hash"] = spec["task_spec_hash"]
    resolved["contracts"] = contract_snapshot()
    from tasks.registry import task_contract, get_task
    task = get_task(configured_task)
    adapters = task.distillation_adapters()
    collaboration = resolved["collaboration"]
    selected_adapter = collaboration.get("adapter")
    if collaboration.get("mode") != "never" and not adapters:
        raise TaskSpecError(
            f"Task {configured_task!r} enables collaboration but registers no "
            "distillation adapter")
    if selected_adapter and selected_adapter not in adapters:
        raise TaskSpecError(
            f"Task {configured_task!r} does not register collaboration adapter "
            f"{selected_adapter!r}")
    resolved["task_contract"] = task_contract(configured_task)
    task.validate_config(resolved)
    resolved["baseline_source_hash"] = baseline_doc["baseline_hash"]
    executable_baseline = {
        key: value for key, value in resolved["baseline"].items()
        if key not in {"id", "mode", "finetune_candidates"}}
    resolved["baseline_hash"] = canonical_hash(executable_baseline)
    resolved["protocol_hash"] = config_hash(resolved)
    return spec, baseline_doc, resolved


def persist_compiled_protocol(task_spec_path: str | Path) -> tuple[Path, dict, dict, dict]:
    spec, baseline, resolved = compile_task_spec(task_spec_path)
    root = Path(resolved["artifacts"]["root"])
    root.mkdir(parents=True, exist_ok=True)
    raw = copy.deepcopy(resolved)
    raw.pop("protocol_hash", None)
    output = root / "resolved_protocol.yaml"
    output.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (root / "task_spec.yaml").write_text(
        Path(spec["source"]).read_text(encoding="utf-8"), encoding="utf-8")
    (root / "baseline_source.yaml").write_text(
        Path(baseline["source"]).read_text(encoding="utf-8"), encoding="utf-8")
    return output, spec, baseline, resolved
