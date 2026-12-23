"""Structured Strategy Agent plan validation and manifest cross-checks."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import yaml


class StrategyPlanError(ValueError):
    pass


def load_strategy_plan(path: str | Path, expected_experiment: str,
                       manifest_research: Mapping | None = None) -> dict:
    path = Path(path).resolve()
    if not path.is_file():
        raise StrategyPlanError(f"Strategy Plan not found: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, Mapping):
        raise StrategyPlanError("Strategy Plan root must be a mapping")
    payload = dict(payload)
    if int(payload.get("schema_version", 0)) != 1:
        raise StrategyPlanError("Strategy Plan schema_version must be 1")
    required_text = {
        "experiment_id", "hypothesis_id", "causal_mechanism",
        "expected_signature", "falsifier", "strategy_family",
    }
    missing = sorted(key for key in required_text
                     if not str(payload.get(key, "")).strip())
    if missing:
        raise StrategyPlanError(f"Strategy Plan is missing: {missing}")
    if payload["experiment_id"] != expected_experiment:
        raise StrategyPlanError(
            f"Strategy Plan targets {payload['experiment_id']!r}, expected {expected_experiment!r}")
    if payload.get("strategy_mode") not in {"new", "continuation"}:
        raise StrategyPlanError("Strategy Plan strategy_mode must be new or continuation")
    evidence = payload.get("evidence")
    if not isinstance(evidence, list) or not evidence or not all(
            isinstance(item, str) and item.strip() for item in evidence):
        raise StrategyPlanError("Strategy Plan evidence must be a non-empty string list")
    collaboration = payload.get("collaboration")
    if not isinstance(collaboration, Mapping):
        raise StrategyPlanError("Strategy Plan collaboration must be a mapping")
    recommendation = collaboration.get("recommendation")
    if recommendation not in {"collaborate", "skip", "defer"}:
        raise StrategyPlanError(
            "collaboration.recommendation must be collaborate, skip, or defer")
    if not str(collaboration.get("diversity_hypothesis", "")).strip():
        raise StrategyPlanError("collaboration.diversity_hypothesis is required")

    if manifest_research is not None:
        pairs = {
            "hypothesis_id": "hypothesis_id",
            "strategy_family": "strategy_family",
            "strategy_mode": "strategy_mode",
            "causal_mechanism": "causal_variable",
            "expected_signature": "expected_signature",
            "falsifier": "falsifier",
        }
        mismatches = {
            plan_key: {"plan": payload.get(plan_key),
                       "manifest": manifest_research.get(manifest_key)}
            for plan_key, manifest_key in pairs.items()
            if payload.get(plan_key) != manifest_research.get(manifest_key)
        }
        for plan_key, manifest_key in {
                "diversity_hypothesis": "diversity_hypothesis",
                "recommendation": "collaboration_recommendation"}.items():
            if collaboration.get(plan_key) != manifest_research.get(manifest_key):
                mismatches[f"collaboration.{plan_key}"] = {
                    "plan": collaboration.get(plan_key),
                    "manifest": manifest_research.get(manifest_key),
                }
        if mismatches:
            raise StrategyPlanError(
                f"Strategy Plan and manifest research metadata disagree: {mismatches}")
    payload["source"] = str(path)
    return payload
