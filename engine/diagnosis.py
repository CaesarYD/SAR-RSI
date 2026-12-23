"""Diagnostic Agent requests, validated reports and Strategy handoffs."""

from __future__ import annotations

from pathlib import Path

import yaml

from engine.agent_reports import load_diagnostic_analysis
from engine.stop_policy import evaluate_stop_policy
from engine.metrics import metric_value


def _diagnostic_context(state: dict, spec: dict, memory: dict) -> dict:
    rounds = memory.get("rounds", [])
    latest = rounds[-1] if rounds else {}
    baseline_round = next(
        (item for item in rounds if int(item.get("round_idx", -1)) == 0), None)
    baseline_metric = metric_value(baseline_round["challenger"]) if baseline_round else None
    champion = memory.get("champion") or {}
    challenger_metrics = [
        metric_value(item["challenger"])
        for item in rounds if int(item.get("round_idx", 0)) > 0
        and item.get("status") != "failed"
        and item.get("challenger")]
    cycle_start = int((state.get("research_space") or {}).get(
        "cycle_start_completed", 0))
    plateau_metrics = None
    if cycle_start > 0:
        # Include the final metric of the previous research space as the
        # comparison anchor, but count patience only in the expanded space.
        plateau_metrics = challenger_metrics[max(0, cycle_start - 1):]
    decision = evaluate_stop_policy(
        baseline_metric, metric_value(champion) if champion else None, challenger_metrics,
        int(state.get("failures", 0)), spec["stopping"],
        spec["metric"]["direction"], float(state.get("gpu_hours", 0.0)),
        spec["compute"].get("max_gpu_hours"), plateau_metrics=plateau_metrics)
    return {
        "rounds": rounds,
        "latest": latest,
        "experiment_id": f"EXP-{int(latest.get('round_idx', 0)):03d}",
        "baseline_metric": baseline_metric,
        "champion": champion,
        "decision": decision,
    }


def write_diagnostic_request(root: str | Path, state: dict, spec: dict,
                             protocol: dict, memory: dict) -> Path:
    root = Path(root)
    requests = root / "agent_requests"
    requests.mkdir(parents=True, exist_ok=True)
    context = _diagnostic_context(state, spec, memory)
    experiment_id = context["experiment_id"]
    payload = {
        "request": "diagnose_completed_experiment",
        "experiment_id": experiment_id,
        "agent_contract": protocol["contracts"]["agents"]["diagnostic"],
        "technical_reports": [
            str(path.relative_to(root)) for path in sorted(
                (root / "reports").glob("TTR-*.yaml"))],
        "experiment_summary": f"experiments/{experiment_id}/round_summary.json",
        "baseline_metric": context["baseline_metric"],
        "champion": context["champion"],
        "latest_round": context["latest"],
        "deterministic_stop_preview": context["decision"].as_dict(),
        "required_output": f"experiments/{experiment_id}/diagnostic_report.yaml",
        "template": "docs/templates/diagnostic-report.yaml",
        "constraint": (
            "The Agent explains evidence; it cannot override the deterministic stop decision."),
    }
    path = requests / f"{experiment_id}-diagnostic-request.yaml"
    path.write_text(yaml.safe_dump(
        payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def finalize_diagnosis(root: str | Path, state: dict, spec: dict,
                       memory: dict, analysis_path: str | Path) -> tuple[dict, Path, Path]:
    root = Path(root)
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    context = _diagnostic_context(state, spec, memory)
    analysis = load_diagnostic_analysis(analysis_path, context["experiment_id"])
    revision = max(1, len(context["rounds"]))
    report_id = f"TTR-{revision:03d}"
    report = {
        "report_id": report_id, "kind": "baseline" if revision == 1 else "experiment",
        "latest_experiment": context["experiment_id"],
        "baseline_metric": context["baseline_metric"],
        "champion": context["champion"],
        "latest_round": context["latest"],
        "agent_analysis": {
            key: value for key, value in analysis.items() if key != "source"},
        "agent_source": analysis["source"],
        "stop_decision": context["decision"].as_dict(),
    }
    yaml_path = reports / f"{report_id}.yaml"
    md_path = reports / f"{report_id}.md"
    yaml_path.write_text(yaml.safe_dump(
        report, sort_keys=False, allow_unicode=True), encoding="utf-8")
    decision = context["decision"]
    residuals = "\n".join(
        f"- {item}" for item in analysis.get("residual_gaps", [])) or "- None recorded"
    evidence = "\n".join(f"- {item}" for item in analysis["evidence"])
    md_path.write_text(
        f"# {report_id} Diagnostic Report\n\n"
        f"- Latest experiment: `{context['experiment_id']}`\n"
        f"- Baseline metric: `{context['baseline_metric']}`\n"
        f"- Champion metric: `{metric_value(context['champion'])}`\n"
        f"- Deterministic decision: **{decision.status}**\n"
        f"- Reason: {decision.reason}\n"
        f"- Gain over baseline: `{decision.gain_over_baseline}`\n\n"
        f"## Hypothesis outcome\n\n{analysis['hypothesis_outcome']}\n\n"
        f"## Evidence\n\n{evidence}\n\n"
        f"## Champion assessment\n\n{analysis['champion_assessment']}\n\n"
        f"## Residual gaps\n\n{residuals}\n\n"
        f"## Next strategy guidance\n\n{analysis['next_strategy_guidance']}\n",
        encoding="utf-8")
    return report, yaml_path, md_path


def write_strategy_request(root: str | Path, state: dict, spec: dict,
                           protocol: dict, memory: dict) -> Path:
    root = Path(root)
    requests = root / "agent_requests"
    requests.mkdir(parents=True, exist_ok=True)
    experiment_id = f"EXP-{int(state['next_experiment']):03d}"
    latest_reports = sorted((root / "reports").glob("TTR-*.yaml"))
    is_detection = (protocol.get("task") or {}).get("plugin") == "object_detection"
    evaluated_families, evaluated_mechanisms = set(), set()
    for round_entry in memory.get("rounds", []):
        if int(round_entry.get("round_idx", 0)) < 1:
            continue
        proposal = ((round_entry.get("challenger") or {}).get("proposal") or {})
        research = proposal.get("research") or {}
        family = research.get("strategy_family") or research.get("family")
        if family:
            evaluated_families.add(str(family))
        if proposal.get("mechanism_key"):
            evaluated_mechanisms.add(str(proposal["mechanism_key"]))
    payload = {
        "request": "design_one_challenger", "experiment_id": experiment_id,
        "task_capabilities": protocol.get("task_contract", {}),
        "agent_contract": protocol["contracts"]["agents"]["strategy"],
        "downstream_contracts": {
            "experiment_agent": protocol["contracts"]["agents"]["experiment"],
            "monitor_skill": protocol["contracts"]["skills"]["monitor"],
            "diagnostic_agent": protocol["contracts"]["agents"]["diagnostic"],
        },
        "task_spec": str(root / "task_spec.yaml"),
        "resolved_protocol": str(root / "resolved_protocol.yaml"),
        "technical_reports": [str(path) for path in latest_reports],
        "current_champion": memory.get("champion"),
        "evaluated_fingerprints": memory.get("strategy_progress", {}).get("fingerprints", []),
        "evaluated_strategy_families": sorted(evaluated_families),
        "evaluated_mechanism_keys": sorted(evaluated_mechanisms),
        "research_space": state.get("research_space") or {
            "mode": "exploration", "active_expansion": None},
        "collaboration_policy": spec["collaboration"],
        "required_outputs": {
            "strategy_plan": f"experiments/{experiment_id}/strategy_plan.yaml",
            "manifest": f"experiments/{experiment_id}/challenger_manifest.json",
            "plugins": f"experiments/{experiment_id}/plugins/",
        },
        "templates": {
            "strategy_plan": "docs/templates/strategy-plan.yaml",
            "manifest": (
                "docs/templates/detection-challenger-manifest.json"
                if is_detection else "docs/templates/challenger-manifest.json"),
        },
        "constraints": [
            "one causal mechanism per experiment", "do not modify EXP-000",
            "declare fixed and tunable parameter ownership",
            "strategy_family names an executable mechanism family, never a numeric variable",
            "bundle compatible numeric dimensions into one initial Optuna study",
            "a family/mechanism already listed above cannot create another outer EXP",
            "declare diversity hypothesis and collaboration recommendation",
        ] + ([
            "object_detection requires five spaces including top-level "
            "detection_head; pin or tune every consumed head parameter",
        ] if is_detection else []),
    }
    active = (state.get("research_space") or {}).get("active_expansion")
    if active:
        payload["approved_expansion"] = active
        payload["constraints"].extend([
            f"strategy_plan.research_space.expansion_id must equal {active['expansion_id']}",
            "strategy_family must be one of approved_expansion.remaining_families",
            "copy every mandatory expansion experiment requirement into the Strategy Plan",
        ])
    task_schema = (protocol.get("task_contract") or {}).get("strategy_schema", {})
    if task_schema.get("manifest_version") == 2:
        payload["templates"]["manifest"] = task_schema.get(
            "template", "docs/templates/task-challenger-manifest.json")
    path = requests / f"{experiment_id}-strategy-request.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path
