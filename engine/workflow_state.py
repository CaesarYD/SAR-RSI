"""Authoritative control state for TaskSpec-driven AutoResearch runs."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path


WORKFLOW_PHASES = {
    "grounding", "preflight", "grounding_analysis", "baseline_ready",
    "baseline_running", "strategy_ready", "strategy_verification",
    "independent_search", "collaboration_decision", "collaboration",
    "diagnosis", "research_space_expansion", "awaiting_strategy", "stopped", "failed",
}


def _now():
    return datetime.now(timezone.utc).isoformat()


class WorkflowStateStore:
    SCHEMA_VERSION = 1

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.path = self.root / "workflow_state.json"
        self.events_path = self.root / "events.jsonl"

    def load(self) -> dict | None:
        if not self.path.is_file():
            return None
        state = json.loads(self.path.read_text(encoding="utf-8"))
        if int(state.get("schema_version", 0)) != self.SCHEMA_VERSION:
            raise ValueError("Unsupported workflow state schema")
        return state

    def save(self, state: dict) -> dict:
        self.root.mkdir(parents=True, exist_ok=True)
        state["updated_at"] = _now()
        temporary = self.path.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, self.path)
        return state

    def event(self, name: str, **payload):
        self.root.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(
                {"timestamp": _now(), "event": name, **payload},
                ensure_ascii=False, default=str) + "\n")

    def initialize(self, spec: dict, baseline: dict, protocol: dict) -> dict:
        existing = self.load()
        if existing:
            if existing["task_spec_hash"] != spec["task_spec_hash"]:
                raise ValueError("Run root is locked to a different TaskSpec")
            if existing["protocol_hash"] != protocol["protocol_hash"]:
                raise ValueError("Run root is locked to a different resolved protocol")
            return existing
        now = _now()
        state = {
            "schema_version": self.SCHEMA_VERSION,
            "run_id": now.replace(":", "").replace("+", "_") + "_" + uuid.uuid4().hex[:8],
            "status": "running", "phase": "grounding",
            "created_at": now, "updated_at": now,
            "task_spec_hash": spec["task_spec_hash"],
            "baseline_hash": protocol["baseline_hash"],
            "baseline_source_hash": baseline["baseline_hash"],
            "protocol_hash": protocol["protocol_hash"],
            "baseline": None, "champion": None,
            "next_experiment": 0, "completed_challengers": [],
            "failures": 0, "gpu_hours": 0.0, "active_job": None,
            "last_report": None, "last_decision": None,
            "research_space": {
                "mode": "exploration",
                "expansion_cycles": 0,
                "cycle_start_completed": 0,
                "active_expansion": None,
                "history": [],
            },
        }
        self.save(state)
        self.event("workflow_initialized", run_id=state["run_id"],
                   task_spec_hash=state["task_spec_hash"],
                   baseline_hash=state["baseline_hash"],
                   protocol_hash=state["protocol_hash"])
        return state

    def transition(self, phase: str, **updates) -> dict:
        if phase not in WORKFLOW_PHASES:
            raise ValueError(f"Unknown workflow phase: {phase}")
        state = self.load()
        if state is None:
            raise RuntimeError("Workflow has not been initialized")
        state["phase"] = phase
        state.update(updates)
        self.save(state)
        self.event("phase_changed", run_id=state["run_id"], phase=phase)
        return state

    def set_active_job(self, pid: int, command: list[str], log: Path, experiment_id: str):
        return self.transition(
            "baseline_running" if experiment_id == "EXP-000" else "independent_search",
            active_job={"pid": int(pid), "command": list(command), "log": str(log),
                        "experiment_id": experiment_id, "started_at": _now()})

    def clear_active_job(self, returncode: int, gpu_hours: float):
        state = self.load()
        state["active_job"] = None
        state["gpu_hours"] = float(state.get("gpu_hours", 0.0)) + float(gpu_hours)
        self.save(state)
        self.event("job_finished", run_id=state["run_id"], returncode=returncode,
                   gpu_hours=gpu_hours)
        return state
