"""Validation for reasoning artifacts submitted by Grounding/Diagnostic Agents."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import yaml


class AgentReportError(ValueError):
    pass


def _load(path: str | Path, label: str) -> tuple[dict, Path]:
    path = Path(path).resolve()
    if not path.is_file():
        raise AgentReportError(f"{label} not found: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise AgentReportError(f"{label} root must be a mapping")
    payload = dict(payload)
    if int(payload.get("schema_version", 0)) != 1:
        raise AgentReportError(f"{label} schema_version must be 1")
    return payload, path


def load_grounding_analysis(path: str | Path) -> dict:
    payload, source = _load(path, "Grounding Agent report")
    if payload.get("report_id") != "TTR-000":
        raise AgentReportError("Grounding Agent report_id must be TTR-000")
    required = {
        "dataset_profile", "model_profile", "domain_gap", "data_regime",
        "task_difficulty", "compute_constraints", "conclusion",
    }
    missing = sorted(key for key in required
                     if payload.get(key) is None or payload.get(key) == "")
    if missing:
        raise AgentReportError(f"Grounding Agent report is missing: {missing}")
    payload["source"] = str(source)
    return payload


def load_diagnostic_analysis(path: str | Path, experiment_id: str) -> dict:
    payload, source = _load(path, "Diagnostic Agent report")
    if payload.get("experiment_id") != experiment_id:
        raise AgentReportError(
            f"Diagnostic Agent report targets {payload.get('experiment_id')!r}, "
            f"expected {experiment_id!r}")
    required_text = {"hypothesis_outcome", "champion_assessment",
                     "next_strategy_guidance"}
    missing = sorted(key for key in required_text
                     if not str(payload.get(key, "")).strip())
    if missing:
        raise AgentReportError(f"Diagnostic Agent report is missing: {missing}")
    for key in ("evidence", "residual_gaps"):
        value = payload.get(key)
        if not isinstance(value, list) or not all(
                isinstance(item, str) and item.strip() for item in value):
            raise AgentReportError(f"Diagnostic Agent {key} must be a string list")
    if not payload["evidence"]:
        raise AgentReportError("Diagnostic Agent evidence cannot be empty")
    payload["source"] = str(source)
    return payload
