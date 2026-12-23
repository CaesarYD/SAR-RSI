"""Task-owned strategy declarations and validation for extensible manifests."""
import hashlib
import json


def legacy_strategy_schema(detection=False):
    spaces = ["peft", "augmentation", "optimization", "loss_regularization"]
    if detection:
        spaces.append("detection_head")
    return {"manifest_version": 1, "required_spaces": spaces,
            "parameter_ownership": "explicit_fixed_or_tunable",
            "template": "docs/templates/" + (
                "detection-challenger-manifest.json" if detection else "challenger-manifest.json")}


def validate_task_manifest(payload, task, manifest_path="", agent_label=""):
    from engine.proposer import (
        CompositeProposalError, ValidatedCompositeProposal, _coerce,
        _distribution_from_spec, composite_fingerprint)
    from tasks.distillation import implementation_identity
    schema = task.strategy_schema()
    if payload.get("schema_version") != 2 or schema.get("manifest_version") != 2:
        raise CompositeProposalError("Task requires its declared manifest version")
    if set(payload) != {"schema_version", "task", "components", "research", "plugins"}:
        raise CompositeProposalError("Task manifest requires task/components/research/plugins")
    if payload["task"] != {"plugin": task.id}:
        raise CompositeProposalError("Manifest task does not match selected plugin")
    sections = payload["components"]
    if not isinstance(sections, dict) or set(sections) != set(schema["spaces"]):
        raise CompositeProposalError("Manifest must declare exactly the task-owned spaces")
    components, fixed, search, search_schema, normalized = {}, {}, {}, {}, {}
    for space, available in schema["spaces"].items():
        section = sections[space]
        if not isinstance(section, dict) or set(section) != {
                "component_name", "fixed_parameters", "tunable_parameters"}:
            raise CompositeProposalError(f"Invalid component declaration: {space}")
        component = section["component_name"]
        if component not in available:
            raise CompositeProposalError(f"Unknown {space} component: {component}")
        specs = available[component]
        parameters = section["fixed_parameters"]
        tunable = section["tunable_parameters"]
        if not isinstance(parameters, dict) or not isinstance(tunable, dict):
            raise CompositeProposalError("Fixed/tunable parameters must be mappings")
        if set(parameters) & set(tunable) or set(parameters) | set(tunable) != set(specs):
            raise CompositeProposalError(f"Every consumed {space} parameter needs one owner")
        if (set(parameters) | set(tunable)) & (set(fixed) | set(search)):
            raise CompositeProposalError("Parameter names must have exactly one component owner")
        fixed.update({key: _coerce(key, value, specs[key]) for key, value in parameters.items()})
        for key, distribution in tunable.items():
            search[key], search_schema[key] = _distribution_from_spec(key, distribution, specs[key])
        components[space] = component
        normalized[space] = section
    research = payload["research"]
    required = ("hypothesis_id", "strategy_family", "strategy_mode", "causal_variable",
                "expected_signature", "falsifier", "diversity_hypothesis", "collaboration_recommendation")
    if not isinstance(research, dict) or any(
            not isinstance(research.get(key), str) or not research[key].strip() for key in required):
        raise CompositeProposalError("Complete non-empty research metadata is required")
    family = research["strategy_family"]
    if not all(c.islower() or c.isdigit() or c == "_" for c in family):
        raise CompositeProposalError("strategy_family requires lowercase letters/digits/underscores")
    if family in fixed or family in search:
        raise CompositeProposalError("A numeric variable cannot be a strategy_family")
    if research["strategy_mode"] not in {"new", "continuation"}:
        raise CompositeProposalError("Invalid strategy_mode")
    if research["strategy_mode"] == "continuation":
        if research.get("continuation_reason") not in {"budget_incomplete", "boundary_hit", "interaction_evidence"}:
            raise CompositeProposalError("Continuation requires a supported reason")
        evidence = research.get("continuation_evidence")
        if not isinstance(evidence, list) or not evidence or not all(isinstance(v, str) and v.strip() for v in evidence):
            raise CompositeProposalError("Continuation requires evidence references")
    if research["collaboration_recommendation"] not in {"collaborate", "skip", "defer"}:
        raise CompositeProposalError("Invalid collaboration recommendation")
    implementation = {task.id: implementation_identity(type(task))}
    identity = {"task": task.id, "components": components}
    mechanism = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]
    fingerprint = composite_fingerprint(identity, fixed, implementation, search_schema)
    return ValidatedCompositeProposal(
        method_name=next(iter(components.values())), args=fixed, components=components,
        subspaces=normalized, implementation_ids=implementation,
        hypothesis=research["causal_variable"], rationale=research["expected_signature"],
        manifest_path=manifest_path, agent_label=agent_label, fingerprint=fingerprint,
        search_space=search, search_space_schema=search_schema,
        hypothesis_id=research["hypothesis_id"], hypothesis_fingerprint=mechanism,
        mechanism_key=mechanism, study_key=fingerprint, research_metadata=research,
        strategy_family=family, strategy_mode=research["strategy_mode"],
        task_metadata={"plugin": task.id}, plugin_files=tuple(payload["plugins"]))
