"""Versioned reasoning/operation contracts used by the TaskSpec workflow."""

from __future__ import annotations

import hashlib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
AGENT_CONTRACTS = {
    "coordinator": PROJECT_ROOT / ".claude" / "agents" / "autoresearch-coordinator.md",
    "grounding": PROJECT_ROOT / ".claude" / "agents" / "grounding-agent.md",
    "strategy": PROJECT_ROOT / ".claude" / "agents" / "strategy-agent.md",
    "experiment": PROJECT_ROOT / ".claude" / "agents" / "experiment-agent.md",
    "diagnostic": PROJECT_ROOT / ".claude" / "agents" / "diagnostic-agent.md",
    "research_expansion": (
        PROJECT_ROOT / ".claude" / "agents" / "research-expansion-agent.md"),
}
SKILL_CONTRACTS = {
    "autoresearch": PROJECT_ROOT / ".claude" / "skills" / "autoresearch" / "SKILL.md",
    "monitor": PROJECT_ROOT / ".claude" / "skills" / "monitor" / "SKILL.md",
    "optuna": PROJECT_ROOT / ".claude" / "skills" / "optuna" / "SKILL.md",
}


def _snapshot(paths: dict[str, Path]) -> dict[str, dict[str, str]]:
    snapshot = {}
    for name, path in paths.items():
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        snapshot[name] = {
            "path": relative,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
            if path.is_file() else "missing",
        }
    return snapshot


def contract_snapshot() -> dict[str, dict[str, dict[str, str]]]:
    return {"agents": _snapshot(AGENT_CONTRACTS), "skills": _snapshot(SKILL_CONTRACTS)}


def missing_contracts() -> list[str]:
    combined = {f"agent:{key}": value for key, value in AGENT_CONTRACTS.items()}
    combined.update({f"skill:{key}": value for key, value in SKILL_CONTRACTS.items()})
    return sorted(name for name, path in combined.items() if not path.is_file())
