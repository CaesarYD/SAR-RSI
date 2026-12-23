"""Structured task-aware proposals for composable fine-tuning agents.

Classification uses the four reusable training spaces.  Object detection adds
``detection_head`` as a fifth, first-class component rather than treating it
as an opaque task attachment.
"""

import hashlib
import inspect
import json
from dataclasses import dataclass
from pathlib import Path

from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution

from strategies.components import METHOD_TO_CLASS
from strategies.components import (
    AUGMENTATION_TO_CLASS,
    LOSS_REGULARIZATION_TO_CLASS,
    OPTIMIZATION_TO_CLASS,
    discover_strategy_plugins,
)
from tasks.detection.heads import DETECTION_HEAD_TO_CLASS


class CompositeProposalError(RuntimeError):
    pass


@dataclass(frozen=True)
class ValidatedCompositeProposal:
    method_name: str
    args: dict
    components: dict
    subspaces: dict
    implementation_ids: dict
    hypothesis: str
    rationale: str
    expected_strengths: tuple = ()
    risks: tuple = ()
    manifest_path: str = ""
    agent_label: str = ""
    fingerprint: str = ""
    search_space: dict = None
    search_space_schema: dict = None
    hypothesis_id: str = ""
    hypothesis_fingerprint: str = ""
    mechanism_key: str = ""
    study_key: str = ""
    research_metadata: dict = None
    strategy_family: str = ""
    strategy_mode: str = "new"
    task_metadata: dict = None
    plugin_files: tuple = ()


SUBSPACE_PARAMETER_SPECS = {
    "augmentation": {
        "sar_rotation": {"type": "float", "low": 0.0, "high": 180.0},
        "sar_vflip": {"type": "bool"},
        "sar_intensity": {"type": "float", "low": 0.0, "high": 0.5},
        "sar_blur_p": {"type": "float", "low": 0.0, "high": 1.0},
        "speckle_noise": {"type": "float", "low": 0.0, "high": 0.2},
        "reprob": {"type": "float", "low": 0.0, "high": 0.5},
        "mixup": {"type": "float", "low": 0.0, "high": 0.5},
        "cutmix": {"type": "float", "low": 0.0, "high": 0.5},
    },
    "optimization": {
        "optimizer": {"type": "categorical", "choices": ["adamw", "sgd", "radam"]},
        "blr": {"type": "float", "low": 1e-5, "high": 0.1},
        "weight_decay": {"type": "float", "low": 0.0, "high": 0.2},
        "warmup_epochs": {"type": "int", "low": 0, "high": 20},
        "layer_decay": {"type": "float", "low": 0.5, "high": 1.0},
        "clip_grad": {"type": "float", "low": 0.1, "high": 5.0},
        "cosine_restarts": {"type": "bool"},
        "restart_period": {"type": "int", "low": 5, "high": 100},
        "restart_mult": {"type": "float", "low": 1.0, "high": 4.0},
    },
    "loss_regularization": {
        "smoothing": {"type": "float", "low": 0.0, "high": 0.2},
        "focal_loss_gamma": {"type": "float", "low": 0.0, "high": 4.0},
        "drop_path": {"type": "float", "low": 0.0, "high": 0.4},
    },
}


# Parameters consumed by a built-in component but intentionally omitted from
# its default Optuna space. New-schema manifests are checked against this
# contract plus ``get_search_space()``. In particular, ``standard_sar``
# consumes no SAR augmentation knobs, so inert parameters cannot manufacture a
# distinct executable fingerprint.
FIXED_ONLY_COMPONENT_SPECS = {
    ("optimization", "standard_optimizer_cosine"): {
        "cosine_restarts": {"type": "bool"},
        "restart_period": {"type": "int", "low": 5, "high": 100},
        "restart_mult": {"type": "float", "low": 1.0, "high": 4.0},
    },
}


def _distribution_spec(distribution):
    if isinstance(distribution, FloatDistribution):
        return {"type": "float", "low": distribution.low,
                "high": distribution.high, "log": distribution.log,
                "step": distribution.step}
    if isinstance(distribution, IntDistribution):
        return {"type": "int", "low": distribution.low,
                "high": distribution.high, "log": distribution.log,
                "step": distribution.step}
    if isinstance(distribution, CategoricalDistribution):
        return {"type": "categorical", "choices": list(distribution.choices)}
    raise TypeError(f"Unsupported distribution: {type(distribution).__name__}")


def _component_specs(component_cls, defaults=None):
    specs = dict(defaults or {})
    for name, distribution in component_cls.get_search_space().items():
        specs[name] = _distribution_spec(distribution)
    return specs


def _component_classes(components):
    return {
        "peft": METHOD_TO_CLASS[components["peft"]],
        "augmentation": AUGMENTATION_TO_CLASS[components["augmentation"]],
        "optimization": OPTIMIZATION_TO_CLASS[components["optimization"]],
        "loss_regularization": LOSS_REGULARIZATION_TO_CLASS[
            components["loss_regularization"]],
    }


def _consumed_parameter_specs(space, component_name, component_cls):
    specs = _component_specs(component_cls)
    specs.update(FIXED_ONLY_COMPONENT_SPECS.get((space, component_name), {}))
    return specs


def _distribution_from_spec(name, payload, allowed):
    if not isinstance(payload, dict) or "type" not in payload:
        raise CompositeProposalError(
            f"Tunable parameter {name!r} needs a distribution with a type")
    kind = payload["type"]
    if kind == "bool":
        normalized = {"type": "categorical", "choices": [False, True]}
        distribution = CategoricalDistribution(normalized["choices"])
    elif kind == "categorical":
        if set(payload) != {"type", "choices"}:
            raise CompositeProposalError(
                f"Categorical distribution for {name!r} needs only type/choices")
        choices = [_coerce(name, choice, allowed) for choice in payload["choices"]]
        if not choices:
            raise CompositeProposalError(
                f"Categorical distribution for {name!r} needs choices")
        normalized = {"type": kind, "choices": choices}
        distribution = CategoricalDistribution(choices)
    elif kind in {"float", "int"}:
        permitted = {"type", "low", "high", "log", "step"}
        if set(payload) - permitted or not {"low", "high"} <= set(payload):
            raise CompositeProposalError(
                f"{kind.title()} distribution for {name!r} needs low/high and "
                "optional log/step")
        low = _coerce(name, payload["low"], allowed)
        high = _coerce(name, payload["high"], allowed)
        if low > high:
            raise CompositeProposalError(
                f"Tunable parameter {name!r} has low greater than high")
        log = bool(payload.get("log", False))
        step = payload.get("step")
        if step is not None:
            step = int(step) if kind == "int" else float(step)
            if step <= 0:
                raise CompositeProposalError(
                    f"Tunable parameter {name!r} needs a positive step")
        if log and step is not None:
            raise CompositeProposalError(
                f"Tunable parameter {name!r} cannot combine log and step")
        normalized = {"type": kind, "low": low, "high": high, "log": log}
        if step is not None:
            normalized["step"] = step
        if kind == "int":
            distribution = IntDistribution(
                low, high, log=log, step=step if step is not None else 1)
        else:
            distribution = FloatDistribution(
                low, high, log=log, step=step)
    else:
        raise CompositeProposalError(
            f"Unsupported distribution type {kind!r} for {name!r}")
    return distribution, normalized


def build_strategy_catalogue(plugin_files=None):
    # Importing the dataset module registers the built-in augmentation. Agent-
    # generated plugin modules must likewise be imported before this function.
    # Task plugins register their own components (e.g. detection's ssdd_det
    # augmentation and standard_detection loss).
    discover_strategy_plugins(plugin_files=plugin_files)
    import util.datasets_for_tune  # noqa: F401
    from tasks.registry import discover_task_plugins
    discover_task_plugins()

    return {
        "peft": {
            name: _component_specs(method_cls)
            for name, method_cls in sorted(METHOD_TO_CLASS.items())
        },
        "augmentation": {
            name: _component_specs(cls, SUBSPACE_PARAMETER_SPECS["augmentation"])
            for name, cls in sorted(AUGMENTATION_TO_CLASS.items())
        },
        "optimization": {
            name: _component_specs(cls, SUBSPACE_PARAMETER_SPECS["optimization"])
            for name, cls in sorted(OPTIMIZATION_TO_CLASS.items())
        },
        "loss_regularization": {
            name: _component_specs(cls, SUBSPACE_PARAMETER_SPECS["loss_regularization"])
            for name, cls in sorted(LOSS_REGULARIZATION_TO_CLASS.items())
        },
    }


# Compatibility import name for old integrations.  New controller code and
# documentation use ``build_strategy_catalogue`` because detection has five
# spaces.
build_four_space_catalogue = build_strategy_catalogue


def _coerce(name, value, spec):
    kind = spec["type"]
    if kind == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in {"true", "false"}:
            return value.lower() == "true"
        raise CompositeProposalError(f"{name} must be true or false")
    if kind == "categorical":
        if all(isinstance(choice, bool) for choice in spec["choices"]):
            if isinstance(value, str) and value.lower() in {"true", "false"}:
                return value.lower() == "true"

        for choice in spec["choices"]:
            if value == choice or str(value) == str(choice):
                return choice
        raise CompositeProposalError(f"{name} must be one of {spec['choices']}")
    try:
        number = int(value) if kind == "int" else float(value)
    except (TypeError, ValueError) as exc:
        raise CompositeProposalError(f"{name} must be a {kind}") from exc
    if kind == "int" and isinstance(value, float) and not value.is_integer():
        raise CompositeProposalError(f"{name} must be an integer")
    if not spec["low"] <= number <= spec["high"]:
        raise CompositeProposalError(
            f"{name}={number} is outside [{spec['low']}, {spec['high']}]")
    return number


def _implementation_id(component_cls):
    try:
        source = inspect.getsource(component_cls)
    except (OSError, TypeError):
        source = f"{component_cls.__module__}.{component_cls.__qualname__}"
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]


def composite_fingerprint(components, subspace_args, implementation_ids=None,
                          search_space_schema=None):
    payload = {"components": components, "parameters": subspace_args,
               "implementation_ids": implementation_ids or {}}
    if search_space_schema is not None:
        payload["tunable_parameters"] = search_space_schema
    canonical = json.dumps(
        payload,
        sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _validate_detection_task(task, head, explicit_schema):
    """Validate detection's fifth first-class ``detection_head`` space."""
    if not isinstance(task, dict) or task != {"plugin": "object_detection"}:
        raise CompositeProposalError(
            "A detection manifest needs task: {plugin: object_detection}")
    required = {
        "component_name", "fixed_parameters", "hypothesis", "rationale",
        "expected_strengths", "risks",
    }
    if (not isinstance(head, dict) or not required <= set(head)
            or set(head) - required - {"tunable_parameters"}):
        raise CompositeProposalError(
            "detection_head must contain the same component contract as every "
            "other strategy space and optional tunable_parameters")
    name = head["component_name"]
    if name not in DETECTION_HEAD_TO_CLASS:
        raise CompositeProposalError(f"Unknown detection head {name!r}")
    component_cls = DETECTION_HEAD_TO_CLASS[name]
    specs = dict(component_cls.get_parameter_specs())
    fixed, search, schema = {}, {}, {}
    for item in head["fixed_parameters"]:
        if not isinstance(item, dict) or set(item) != {"name", "value"}:
            raise CompositeProposalError(
                "Every detection_head fixed parameter needs name/value")
        parameter = item["name"]
        if parameter in fixed or parameter not in specs:
            raise CompositeProposalError(
                f"Unknown or duplicate detection_head parameter {parameter!r}")
        fixed[parameter] = _coerce(parameter, item["value"], specs[parameter])
    if "tunable_parameters" in head:
        for item in head["tunable_parameters"]:
            if not isinstance(item, dict) or set(item) != {"name", "distribution"}:
                raise CompositeProposalError(
                    "Every detection_head tunable parameter needs name/distribution")
            parameter = item["name"]
            if parameter in fixed or parameter in search or parameter not in specs:
                raise CompositeProposalError(
                    f"Unknown or duplicate detection_head parameter {parameter!r}")
            distribution, normalized = _distribution_from_spec(
                parameter, item["distribution"], specs[parameter])
            search[parameter] = distribution
            schema[parameter] = normalized
    else:
        for parameter, distribution in component_cls.get_search_space().items():
            if parameter not in fixed:
                search[parameter] = distribution
                schema[parameter] = _distribution_spec(distribution)
    missing = sorted(
        set(component_cls.required_parameters()).difference(fixed).difference(search))
    if missing:
        raise CompositeProposalError(
            "detection_head must pin or tune every required parameter; missing: "
            f"{missing}")
    if explicit_schema and "tunable_parameters" not in head:
        raise CompositeProposalError(
            "An explicit search schema must declare detection_head.tunable_parameters")
    hypothesis = str(head["hypothesis"]).strip()
    rationale = str(head["rationale"]).strip()
    if not hypothesis or not rationale:
        raise CompositeProposalError("detection_head hypothesis/rationale cannot be empty")
    normalized = {
        "component_name": name,
        "parameters": fixed,
        "tunable_parameters": schema,
        "hypothesis": hypothesis,
        "rationale": rationale,
        "expected_strengths": [str(x) for x in head["expected_strengths"]],
        "risks": [str(x) for x in head["risks"]],
    }
    return {
        "args": {
            "task_plugin": "object_detection", "detection_head": name,
            "detection_head_params": fixed,
        },
        "component": name,
        "implementation_id": _implementation_id(component_cls),
        "search": search,
        "schema": schema,
        "normalized": normalized,
    }


def validate_composite_proposal(payload, catalogue, agent_label="",
                                manifest_path=""):
    required = {"peft", "augmentation", "optimization", "loss_regularization"}
    optional = {"research", "task", "detection_head", "plugins"}
    if (not isinstance(payload, dict) or not required <= set(payload)
            or set(payload) - required - optional):
        raise CompositeProposalError(
            f"Proposal must contain four reusable subspaces, with "
            "task/detection_head together for object detection, and optional "
            "research metadata: "
            f"{sorted(required)}")
    is_detection = payload.get("task") is not None or payload.get("detection_head") is not None
    if is_detection and (payload.get("task") is None or payload.get("detection_head") is None):
        raise CompositeProposalError(
            "Detection manifests must declare task and detection_head together")
    explicit_schema = any(
        isinstance(payload[space], dict)
        and "tunable_parameters" in payload[space]
        for space in required)
    if explicit_schema:
        missing_schema = sorted(
            space for space in required
            if (not isinstance(payload[space], dict)
                or "tunable_parameters" not in payload[space]))
        if missing_schema:
            raise CompositeProposalError(
                "An explicit search schema must declare tunable_parameters "
                "for all four reusable subspaces; missing: "
                f"{missing_schema}")
    components, subspace_args, normalized = {}, {}, {}
    flat_args, owners, tunable_owners = {}, {}, {}
    search_space, search_space_schema = {}, {}
    for space in ("peft", "augmentation", "optimization", "loss_regularization"):
        section = payload[space]
        required_keys = {
            "component_name", "fixed_parameters", "hypothesis", "rationale",
            "expected_strengths", "risks",
        }
        if (not isinstance(section, dict) or not required_keys <= set(section)
                or set(section) - required_keys - {"tunable_parameters"}):
            raise CompositeProposalError(
                f"{space} must contain {sorted(required_keys)} and optional "
                "tunable_parameters")
        component = section["component_name"]
        if component not in catalogue[space]:
            raise CompositeProposalError(
                f"Unknown {space} component {component!r}; a coding agent must "
                "implement and register it before it can be executed")
        component_cls = {
            "peft": METHOD_TO_CLASS,
            "augmentation": AUGMENTATION_TO_CLASS,
            "optimization": OPTIMIZATION_TO_CLASS,
            "loss_regularization": LOSS_REGULARIZATION_TO_CLASS,
        }[space][component]
        consumed_specs = _consumed_parameter_specs(
            space, component, component_cls)
        validation_specs = (
            consumed_specs if explicit_schema else catalogue[space][component])
        params = {}
        for item in section["fixed_parameters"]:
            if not isinstance(item, dict) or set(item) != {"name", "value"}:
                raise CompositeProposalError(
                    f"Every {space} parameter needs only name and value")
            name = item["name"]
            if name in params:
                raise CompositeProposalError(f"Duplicate {space} parameter {name}")
            if name not in validation_specs:
                detail = (
                    "is not consumed by" if explicit_schema else
                    "does not belong to")
                raise CompositeProposalError(
                    f"Parameter {name!r} {detail} {space}/{component}")
            value = _coerce(name, item["value"], validation_specs[name])
            if name in flat_args and flat_args[name] != value:
                raise CompositeProposalError(
                    f"Parameter {name!r} conflicts between {owners[name]} and {space}")
            params[name] = value
            flat_args[name] = value
            owners[name] = space

        component_search = component_cls.get_search_space()
        if "tunable_parameters" in section:
            component_search = {}
            for item in section["tunable_parameters"]:
                if not isinstance(item, dict) or set(item) != {"name", "distribution"}:
                    raise CompositeProposalError(
                        f"Every {space} tunable parameter needs name/distribution")
                name = item["name"]
                if name in params:
                    raise CompositeProposalError(
                        f"Parameter {name!r} cannot be both fixed and tunable")
                if name in component_search or name in tunable_owners:
                    raise CompositeProposalError(
                        f"Duplicate tunable parameter {name!r}")
                if name not in consumed_specs:
                    raise CompositeProposalError(
                        f"Tunable parameter {name!r} is not consumed by "
                        f"{space}/{component}")
                distribution, schema = _distribution_from_spec(
                    name, item["distribution"], consumed_specs[name])
                component_search[name] = distribution
                search_space_schema[name] = schema
                tunable_owners[name] = space
        else:
            component_search = {
                name: distribution
                for name, distribution in component_search.items()
                if name not in params}
            for name, distribution in component_search.items():
                if name in tunable_owners:
                    raise CompositeProposalError(
                        f"Search parameter {name!r} is owned by both "
                        f"{tunable_owners[name]} and {space}")
                search_space_schema[name] = _distribution_spec(distribution)
                tunable_owners[name] = space
        search_space.update(component_search)

        hypothesis = str(section["hypothesis"]).strip()
        rationale = str(section["rationale"]).strip()
        if not hypothesis or not rationale:
            raise CompositeProposalError(f"{space} hypothesis/rationale cannot be empty")
        components[space] = component
        subspace_args[space] = params
        normalized[space] = {
            "component_name": component,
            "parameters": params,
            "tunable_parameters": {
                name: search_space_schema[name] for name in component_search},
            "hypothesis": hypothesis,
            "rationale": rationale,
            "expected_strengths": [str(x) for x in section["expected_strengths"]],
            "risks": [str(x) for x in section["risks"]],
        }

    focal = float(flat_args.get("focal_loss_gamma", 0.0))
    if focal > 0 and any(float(flat_args.get(key, 0.0)) > 0
                         for key in ("mixup", "cutmix", "smoothing")):
        raise CompositeProposalError(
            "Focal loss is incompatible with Mixup/CutMix/label smoothing")
    if focal > 0 and explicit_schema and any(
            key in search_space for key in ("mixup", "cutmix", "smoothing")):
        raise CompositeProposalError(
            "Fixed focal loss is incompatible with tunable Mixup/CutMix/smoothing")
    if focal > 0 and not explicit_schema:
        for space, keys in {
                "augmentation": ("mixup", "cutmix"),
                "loss_regularization": ("smoothing",)}.items():
            for key in keys:
                flat_args[key] = 0.0
                subspace_args[space][key] = 0.0
                normalized[space]["parameters"][key] = 0.0

    if ("restart_period" in flat_args or "restart_mult" in flat_args) and not flat_args.get(
            "cosine_restarts", False):
        raise CompositeProposalError(
            "cosine_restarts=true is required with restart_period/restart_mult")

    flat_args.update({
        "augmentation_strategy": components["augmentation"],
        "optimization_strategy": components["optimization"],
        "loss_regularization_strategy": components["loss_regularization"],
    })
    component_classes = _component_classes(components)
    implementation_ids = {
        space: _implementation_id(cls) for space, cls in component_classes.items()}
    task_metadata = {}
    if is_detection:
        detection = _validate_detection_task(
            payload["task"], payload["detection_head"], explicit_schema)
        for name, value in detection["args"].items():
            if name in flat_args and flat_args[name] != value:
                raise CompositeProposalError(
                    f"Detection-head parameter {name!r} conflicts with another space")
            flat_args[name] = value
        components["detection_head"] = detection["component"]
        subspace_args["detection_head"] = detection["normalized"]["parameters"]
        normalized["detection_head"] = detection["normalized"]
        implementation_ids["detection_head"] = detection["implementation_id"]
        search_space.update(detection["search"])
        search_space_schema.update(detection["schema"])
        task_metadata = {"plugin": "object_detection"}
    identity_components = dict(components)
    fingerprint = composite_fingerprint(
        identity_components, {**subspace_args, "task": task_metadata}, implementation_ids,
        search_space_schema if explicit_schema else None)
    research = payload.get("research") or {}
    allowed_research = {
        "hypothesis_id", "family", "strategy_family", "strategy_mode",
        "continuation_reason", "continuation_evidence", "causal_variable",
        "expected_signature", "falsifier", "diversity_hypothesis",
        "collaboration_recommendation"}
    if not isinstance(research, dict) or set(research) - allowed_research:
        raise CompositeProposalError(
            f"research metadata supports only {sorted(allowed_research)}")
    collaboration_recommendation = research.get("collaboration_recommendation")
    if collaboration_recommendation not in {None, "collaborate", "skip", "defer"}:
        raise CompositeProposalError(
            "research.collaboration_recommendation must be collaborate, skip, or defer")
    if explicit_schema:
        required_research = {
            "hypothesis_id", "strategy_family", "strategy_mode", "causal_variable",
            "expected_signature", "falsifier"}
        missing_research = sorted(
            key for key in required_research
            if not str(research.get(key, "")).strip())
        if missing_research:
            raise CompositeProposalError(
                "An explicit search schema requires complete, non-empty "
                f"research metadata; missing: {missing_research}")
    strategy_family = str(research.get("strategy_family", "")).strip()
    if not strategy_family:
        raise CompositeProposalError(
            "research.strategy_family is required; it must name the reusable "
            "mechanism family, not a numeric variable")
    if not all(character.islower() or character.isdigit() or character == "_"
               for character in strategy_family):
        raise CompositeProposalError(
            "research.strategy_family must use lowercase letters, digits, and underscores")
    if strategy_family in search_space or strategy_family in flat_args:
        raise CompositeProposalError(
            "research.strategy_family cannot be the name of a fixed or tunable "
            "numeric parameter")
    strategy_mode = research.get("strategy_mode")
    if strategy_mode not in {"new", "continuation"}:
        raise CompositeProposalError(
            "research.strategy_mode must be new or continuation")
    continuation_reason = research.get("continuation_reason")
    if strategy_mode == "new" and continuation_reason is not None:
        raise CompositeProposalError(
            "research.continuation_reason is only valid for continuation mode")
    if strategy_mode == "continuation":
        if continuation_reason not in {
                "budget_incomplete", "boundary_hit", "interaction_evidence"}:
            raise CompositeProposalError(
                "A continuation requires continuation_reason: budget_incomplete, "
                "boundary_hit, or interaction_evidence")
        continuation_evidence = research.get("continuation_evidence")
        if (not isinstance(continuation_evidence, list) or not continuation_evidence
                or not all(isinstance(item, str) and item.strip()
                           for item in continuation_evidence)):
            raise CompositeProposalError(
                "A continuation requires non-empty continuation_evidence "
                "references to the diagnostic/Optuna evidence")
    hypothesis_id = str(research.get("hypothesis_id", fingerprint)).strip()
    if not hypothesis_id:
        raise CompositeProposalError("research.hypothesis_id cannot be empty")
    # Structural identity deliberately excludes numeric values, search bounds,
    # and free-form hypothesis IDs. Renaming a LoRA rank sweep therefore cannot
    # manufacture a new outer research hypothesis.
    mechanism_canonical = json.dumps(
        {"components": identity_components},
        sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    mechanism_key = hashlib.sha256(
        mechanism_canonical.encode("utf-8")).hexdigest()[:12]
    hypothesis_fingerprint = mechanism_key
    study_key = composite_fingerprint(
        identity_components, {**subspace_args, "task": task_metadata},
        implementation_ids, search_space_schema)
    return ValidatedCompositeProposal(
        method_name=components["peft"], args=flat_args, components=components,
        implementation_ids=implementation_ids,
        subspaces=normalized,
        hypothesis=" | ".join(normalized[s]["hypothesis"] for s in components),
        rationale=" | ".join(normalized[s]["rationale"] for s in components),
        expected_strengths=tuple(
            x for s in components for x in normalized[s]["expected_strengths"]),
        risks=tuple(x for s in components for x in normalized[s]["risks"]),
        manifest_path=manifest_path, agent_label=agent_label,
        fingerprint=fingerprint, search_space=search_space,
        search_space_schema=search_space_schema,
        hypothesis_id=hypothesis_id,
        hypothesis_fingerprint=hypothesis_fingerprint,
        mechanism_key=mechanism_key,
        study_key=study_key, research_metadata=dict(research),
        strategy_family=strategy_family, strategy_mode=strategy_mode,
        task_metadata=task_metadata,
        plugin_files=tuple(str(item) for item in (payload.get("plugins") or ())))


def load_composite_manifest(path, agent_label=""):
    """Load a coding-agent-authored task-aware challenger manifest from disk."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise CompositeProposalError(f"Strategy manifest not found: {manifest_path}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CompositeProposalError(
            f"Could not read strategy manifest {manifest_path}: {exc}") from exc
    raw_plugins = payload.get("plugins") if "plugins" in payload else None
    if raw_plugins is not None and (
            not isinstance(raw_plugins, list) or not all(
                isinstance(item, str) and item.strip() for item in raw_plugins)):
        raise CompositeProposalError("plugins must be a list of non-empty file paths")
    plugin_files = None if raw_plugins is None else [
        str((manifest_path.parent / item).resolve())
        if not Path(item).is_absolute() else str(Path(item).resolve())
        for item in raw_plugins]
    if plugin_files is not None:
        payload["plugins"] = plugin_files
    if payload.get("schema_version") == 2:
        from tasks.registry import get_task
        from tasks.strategy_schema import validate_task_manifest
        # Explicitly allowlisted modules may register task-owned components.
        if plugin_files:
            discover_strategy_plugins(plugin_files=plugin_files)
        return validate_task_manifest(
            payload, get_task((payload.get("task") or {}).get("plugin", "")),
            str(manifest_path.resolve()), agent_label)
    return validate_composite_proposal(
        payload, build_strategy_catalogue(plugin_files), agent_label=agent_label,
        manifest_path=str(manifest_path.resolve()))


class ManifestStrategyLoader:
    """Load one implemented and tested challenger strategy."""

    source = "coding-agent-manifest"

    def __init__(self, manifest):
        self.manifest = str(manifest)
        self.strategy = load_composite_manifest(
            self.manifest, agent_label="challenger")

    def get(self):
        return self.strategy
