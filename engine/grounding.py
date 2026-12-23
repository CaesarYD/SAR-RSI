"""Preflight and technical-report generation before baseline execution."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from pathlib import Path

import yaml

from engine.agent_contracts import missing_contracts
from engine.agent_reports import load_grounding_analysis
from engine.dataset_registry import YamlDatasetRegistry, profile_dataset


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _gpu_inventory() -> list[dict]:
    try:
        import torch
        return [{"index": idx, "name": torch.cuda.get_device_name(idx),
                 "memory_bytes": torch.cuda.get_device_properties(idx).total_memory}
                for idx in range(torch.cuda.device_count())]
    except Exception as exc:
        return [{"available": False, "reason": f"{type(exc).__name__}: {exc}"}]


def build_preflight_report(spec: dict, baseline_doc: dict, protocol: dict) -> dict:
    registry = YamlDatasetRegistry(Path(spec["source"]).parent / spec["dataset"].get(
        "registry", "../datasets/catalog.yaml"))
    dataset = registry.resolve(spec["dataset"]["id"], spec["dataset"].get("preferred_root"))
    baseline = baseline_doc["baseline"]
    checkpoint = Path(str(baseline.get("finetune", protocol.get("assets", {}).get(
        "pretrained", {}).get("path", ""))))
    checks = {
        "dataset_root": dataset.root.is_dir(),
        "checkpoint": baseline.get("mode") == "train_from_scratch" or checkpoint.is_file(),
        "artifact_parent": (
            Path(protocol["artifacts"]["root"]).parent.exists()
            and os.access(Path(protocol["artifacts"]["root"]).parent, os.W_OK)),
        "baseline_mode_supported": baseline.get("mode") in {"train_from_pretrained", "train_from_scratch"},
        "role_and_skill_contracts": not missing_contracts(),
    }
    from tasks.registry import get_task
    task = get_task(protocol["task"]["plugin"])
    checks.update(task.preflight(protocol))
    if baseline.get("mode") == "train_from_scratch":
        checks["baseline_mode_supported"] = bool(getattr(task, "supports_scratch", False))
    requested = int(spec["compute"].get("total_gpus", 0))
    inventory = _gpu_inventory()
    available = len([item for item in inventory if "index" in item])
    checks["gpu_capacity"] = requested == 0 or available >= requested
    validation = spec["dataset"].get("validation") or {}
    final_only = bool((spec["dataset"].get("test") or {}).get("final_only", False))
    checks["no_declared_test_leakage"] = not (
        final_only and validation.get("source") == "test")
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks, "dataset": profile_dataset(dataset),
        "checkpoint": {
            "path": str(checkpoint),
            "size": checkpoint.stat().st_size if checkpoint.is_file() else None,
            "sha256": _sha256(checkpoint) if checkpoint.is_file() else None,
        },
        "environment": {"python": platform.python_version(),
                        "platform": platform.platform(), "pid": os.getpid()},
        "gpus": inventory, "requested_compute": spec["compute"],
    }


def write_grounding_request(root: str | Path, spec: dict, baseline: dict,
                            protocol: dict, preflight: dict) -> Path:
    root = Path(root)
    requests = root / "agent_requests"
    requests.mkdir(parents=True, exist_ok=True)
    dataset = preflight["dataset"]
    task = (protocol.get("task") or {}).get("plugin")
    hard_constraints = ["preserve protocol hash", "never modify EXP-000"]
    if bool((spec["dataset"].get("test") or {}).get("final_only", False)):
        hard_constraints.append("use validation rather than final-only test")
    request = {
        "request": "analyze_grounded_task", "report_id": "TTR-000",
        "agent_contract": protocol["contracts"]["agents"]["grounding"],
        "task": task, "objective": spec["objective"],
        "facts": {
            "dataset": dataset,
            "model": baseline["baseline"].get("model"),
            "fine_tuning": baseline["baseline"].get("finetune_method"),
            "checkpoint": preflight["checkpoint"],
            "validation": spec["dataset"].get("validation"),
            "test": spec["dataset"].get("test"),
            "compute": spec["compute"],
            "preflight": preflight,
        },
        "hard_constraints": hard_constraints,
        "task_capabilities": protocol.get("task_contract", {}),
        "required_output": "reports/TTR-000-grounding.yaml",
        "template": "docs/templates/grounding-report.yaml",
    }
    path = requests / "TTR-000-grounding-request.yaml"
    path.write_text(yaml.safe_dump(
        request, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (root / "preflight_report.json").write_text(
        json.dumps(preflight, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def finalize_grounding_report(root: str | Path, spec: dict, protocol: dict,
                              analysis_path: str | Path) -> tuple[Path, Path]:
    root = Path(root)
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    analysis = load_grounding_analysis(analysis_path)
    report = {
        key: value for key, value in analysis.items() if key != "source"}
    report.update({
        "kind": "grounding", "objective": spec["objective"],
        "task": (protocol.get("task") or {}).get("plugin"),
        "protocol_hash": protocol["protocol_hash"],
        "contracts": protocol["contracts"],
        "agent_source": analysis["source"],
    })
    yaml_path = reports / "TTR-000-grounding.yaml"
    md_path = reports / "TTR-000-grounding.md"
    yaml_path.write_text(yaml.safe_dump(report, sort_keys=False, allow_unicode=True), encoding="utf-8")
    md_path.write_text(
        f"# TTR-000 Grounding\n\n"
        f"- Objective: {spec['objective']}\n"
        f"- Task: `{report['task']}`\n"
        f"- Protocol: `{report['protocol_hash']}`\n\n"
        f"## Dataset profile\n\n{report['dataset_profile']}\n\n"
        f"## Model profile\n\n{report['model_profile']}\n\n"
        f"## Domain gap\n\n{report['domain_gap']}\n\n"
        f"## Data regime\n\n{report['data_regime']}\n\n"
        f"## Task difficulty\n\n{report['task_difficulty']}\n\n"
        f"## Compute constraints\n\n{report['compute_constraints']}\n\n"
        f"## Conclusion\n\n{report['conclusion']}\n\n"
        f"## Next gate\n\nEXP-000 must reproduce and verify the user-owned BaselineSpec before any strategy agent runs.\n",
        encoding="utf-8")
    return yaml_path, md_path
