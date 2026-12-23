"""Auditable research-space expansion after deterministic saturation."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping

import yaml


class ResearchSpaceError(ValueError):
    pass


_FAMILY_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _evaluated(memory: dict) -> tuple[set[str], set[str]]:
    families, mechanisms = set(), set()
    for entry in memory.get("rounds", []):
        if int(entry.get("round_idx", 0)) < 1:
            continue
        proposal = ((entry.get("challenger") or {}).get("proposal") or {})
        research = proposal.get("research") or {}
        family = research.get("strategy_family") or research.get("family")
        mechanism = proposal.get("mechanism_key")
        if family:
            families.add(str(family))
        if mechanism:
            mechanisms.add(str(mechanism))
    return families, mechanisms


def next_expansion_id(state: dict) -> str:
    research_space = state.get("research_space") or {}
    return f"EXPANSION-{int(research_space.get('expansion_cycles', 0)) + 1:03d}"


def write_expansion_request(root: str | Path, state: dict, spec: dict,
                            protocol: dict, memory: dict,
                            diagnostic_report: str | Path,
                            trigger_kind: str = "deterministic_saturation") -> Path:
    root = Path(root)
    requests = root / "agent_requests"
    requests.mkdir(parents=True, exist_ok=True)
    expansion_id = next_expansion_id(state)
    evaluated_families, evaluated_mechanisms = _evaluated(memory)
    latest = (memory.get("rounds") or [{}])[-1]
    policy = spec["research_space"]
    payload = {
        "request": "expand_research_space",
        "expansion_id": expansion_id,
        "trigger": {
            "kind": trigger_kind,
            "experiment_id": f"EXP-{int(latest.get('round_idx', 0)):03d}",
            "diagnostic_report": str(Path(diagnostic_report)),
            "decision": state.get("last_decision"),
        },
        "agent_contract": protocol["contracts"]["agents"]["research_expansion"],
        "task_spec": str(root / "task_spec.yaml"),
        "resolved_protocol": str(root / "resolved_protocol.yaml"),
        "technical_reports": [
            str(path) for path in sorted((root / "reports").glob("TTR-*.yaml"))],
        "current_champion": memory.get("champion"),
        "evaluated_strategy_families": sorted(evaluated_families),
        "evaluated_mechanism_keys": sorted(evaluated_mechanisms),
        "task_capabilities": protocol.get("task_contract", {}),
        "limits": {
            "max_families": int(policy["max_families_per_expansion"]),
            "remaining_expansion_cycles": int(policy["max_expansion_cycles"]) - int(
                (state.get("research_space") or {}).get("expansion_cycles", 0)),
            "remaining_challenger_rounds": int(
                spec["stopping"]["max_completed_challenger_rounds"]) - len(
                    state.get("completed_challengers", [])),
        },
        "mandatory_experiment_requirements": {
            "controlled_contrast": bool(policy["require_controlled_contrast"]),
            "live_parameter_sources": bool(policy["require_live_parameter_sources"]),
            "preregistered_readouts": list(policy["required_readouts"]),
        },
        "required_output": str(
            root / "research_expansions" / f"{expansion_id}.yaml"),
        "template": "docs/templates/research-space-expansion.yaml",
        "constraint": (
            "Propose genuinely new mechanism families justified by residual evidence. "
            "Do not reinterpret saturation as success or change hard budgets."),
    }
    path = requests / f"{expansion_id}-request.yaml"
    path.write_text(yaml.safe_dump(
        payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def load_expansion_report(path: str | Path, expected_id: str, spec: dict,
                          memory: dict) -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise ResearchSpaceError(f"Research-space expansion report not found: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise ResearchSpaceError("Expansion report root must be a mapping")
    payload = dict(payload)
    if int(payload.get("schema_version", 0)) != 1:
        raise ResearchSpaceError("Expansion report schema_version must be 1")
    if payload.get("expansion_id") != expected_id:
        raise ResearchSpaceError(
            f"Expansion report targets {payload.get('expansion_id')!r}, expected {expected_id!r}")
    for key in ("saturation_diagnosis", "space_boundary", "expansion_rationale"):
        if not str(payload.get(key, "")).strip():
            raise ResearchSpaceError(f"Expansion report requires {key}")
    evidence = payload.get("evidence")
    if not isinstance(evidence, list) or not evidence or not all(
            isinstance(item, str) and item.strip() for item in evidence):
        raise ResearchSpaceError("Expansion report evidence must be a non-empty string list")

    families = payload.get("proposed_families")
    limit = int(spec["research_space"]["max_families_per_expansion"])
    if not isinstance(families, list) or not 1 <= len(families) <= limit:
        raise ResearchSpaceError(
            f"Expansion report must propose between 1 and {limit} families")
    evaluated_families, evaluated_mechanisms = _evaluated(memory)
    exhausted = set(str(item) for item in payload.get("exhausted_families", []))
    names = set()
    for index, item in enumerate(families):
        if not isinstance(item, Mapping):
            raise ResearchSpaceError(f"proposed_families[{index}] must be a mapping")
        required = ("strategy_family", "hypothesis_class", "causal_variable",
                    "rationale", "expected_signature", "falsifier")
        missing = [key for key in required if not str(item.get(key, "")).strip()]
        if missing:
            raise ResearchSpaceError(
                f"proposed_families[{index}] is missing: {missing}")
        family = str(item["strategy_family"])
        mechanism = str(item["causal_variable"])
        if not _FAMILY_RE.fullmatch(family):
            raise ResearchSpaceError(
                f"strategy_family must be lower_snake_case: {family!r}")
        if family in names or family in evaluated_families or family in exhausted:
            raise ResearchSpaceError(
                f"strategy_family is duplicate, evaluated, or exhausted: {family!r}")
        if mechanism in evaluated_mechanisms:
            raise ResearchSpaceError(
                f"causal_variable reuses an evaluated mechanism: {mechanism!r}")
        names.add(family)

    requirements = payload.get("experiment_requirements")
    if not isinstance(requirements, Mapping):
        raise ResearchSpaceError("experiment_requirements must be a mapping")
    policy = spec["research_space"]
    contrast = requirements.get("controlled_contrast")
    if policy["require_controlled_contrast"]:
        if not isinstance(contrast, Mapping) or contrast.get("enabled") is not True:
            raise ResearchSpaceError("A controlled within-round contrast is required")
        for key in ("control", "treatment", "single_difference"):
            if not str(contrast.get(key, "")).strip():
                raise ResearchSpaceError(f"controlled_contrast.{key} is required")
    sources = requirements.get("live_parameter_sources", [])
    if policy["require_live_parameter_sources"] and (
            not isinstance(sources, list) or not sources or not all(
                isinstance(item, str) and item.strip() for item in sources)):
        raise ResearchSpaceError("At least one live parameter source is required")
    readouts = requirements.get("preregistered_readouts", [])
    if not isinstance(readouts, list):
        raise ResearchSpaceError("preregistered_readouts must be a list")
    readout_names = set()
    for index, readout in enumerate(readouts):
        if not isinstance(readout, Mapping) or not str(readout.get("name", "")).strip() \
                or not str(readout.get("definition", "")).strip():
            raise ResearchSpaceError(
                f"preregistered_readouts[{index}] requires name and definition")
        readout_names.add(str(readout["name"]))
    missing_readouts = set(policy["required_readouts"]) - readout_names
    if missing_readouts:
        raise ResearchSpaceError(
            f"Missing required preregistered readouts: {sorted(missing_readouts)}")
    payload["source"] = str(path)
    return payload


def finalize_expansion(root: str | Path, state: dict, spec: dict, memory: dict,
                       report_path: str | Path) -> tuple[dict, Path, Path]:
    root = Path(root)
    expansion_id = next_expansion_id(state)
    report = load_expansion_report(report_path, expansion_id, spec, memory)
    output = root / "research_expansions"
    output.mkdir(parents=True, exist_ok=True)
    yaml_path = output / f"{expansion_id}.yaml"
    persisted = {key: value for key, value in report.items() if key != "source"}
    persisted["agent_source"] = report["source"]
    persisted["trigger_decision"] = state.get("last_decision")
    yaml_path.write_text(yaml.safe_dump(
        persisted, sort_keys=False, allow_unicode=True), encoding="utf-8")
    md_path = output / f"{expansion_id}.md"
    family_lines = "\n".join(
        f"- `{item['strategy_family']}`: {item['rationale']}"
        for item in report["proposed_families"])
    md_path.write_text(
        f"# {expansion_id} Research-space Expansion\n\n"
        f"## Saturation diagnosis\n\n{report['saturation_diagnosis']}\n\n"
        f"## Prior space boundary\n\n{report['space_boundary']}\n\n"
        f"## Approved families\n\n{family_lines}\n\n"
        f"## Rationale\n\n{report['expansion_rationale']}\n",
        encoding="utf-8")
    return persisted, yaml_path, md_path
