"""Atomic, resumable state for the coding-agent AutoResearch loop."""

import argparse
import hashlib
import json
import math
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from engine.requirements import (
    EARLY_STOP_MIN_MECHANISM_HYPOTHESES,
    FAMILY_COOLDOWN_ROUNDS,
    FAMILY_MAX_IN_WINDOW,
    FAMILY_WINDOW_ROUNDS,
    FIRST_STRATEGY_ROUND_IDX,
    MEANINGFUL_GAIN_PP,
    MIN_UNIQUE_STRATEGIES,
    PLATEAU_TRIGGER_ROUNDS,
    TARGET_MECHANISM_HYPOTHESES,
    build_control_progress,
    build_hypothesis_progress,
)


PHASES = {
    "bootstrap", "recover", "review", "design", "implement", "verify",
    "smoke", "execute", "extract", "analyze", "archive", "next",
}
STATUSES = {"running", "pausing", "paused", "completed", "blocked"}
SCHEMA_VERSION = 6


def _now():
    return datetime.now(timezone.utc).isoformat()


class EvidenceValidationError(ValueError):
    pass


class AutoResearchState:
    """Persist current control-plane state separately from experiment results."""

    def __init__(
            self, root="auto_research/sar_rsi_hivit_checkpoint800", policy=None,
            protocol_hash=None):
        self.root = Path(root)
        self.state_path = self.root / "state.json"
        self.events_path = self.root / "events.jsonl"
        self.policy = dict(policy or {})
        self.protocol_hash = protocol_hash

    def _requirements(self, existing=None):
        existing = dict(existing or {})
        target = int(existing.get(
            "target_mechanism_hypotheses",
            self.policy.get("target_mechanism_hypotheses",
                            TARGET_MECHANISM_HYPOTHESES)))
        early = int(existing.get(
            "early_stop_minimum_hypotheses",
            self.policy.get("early_stop_minimum_hypotheses",
                            EARLY_STOP_MIN_MECHANISM_HYPOTHESES)))
        plateau = int(existing.get(
            "plateau_rounds",
            self.policy.get("plateau_rounds", PLATEAU_TRIGGER_ROUNDS)))
        meaningful_gain = float(existing.get(
            "meaningful_gain_pp", self.policy.get("meaningful_gain_pp", MEANINGFUL_GAIN_PP)))
        family_window = int(existing.get(
            "family_window_rounds", self.policy.get("family_window_rounds", FAMILY_WINDOW_ROUNDS)))
        family_max = int(existing.get(
            "family_max_in_window", self.policy.get("family_max_in_window", FAMILY_MAX_IN_WINDOW)))
        family_cooldown = int(existing.get(
            "family_cooldown_rounds", self.policy.get("family_cooldown_rounds", FAMILY_COOLDOWN_ROUNDS)))
        if (target < 1 or early < 1 or early > target or plateau < 1
                or meaningful_gain < 0 or family_window < 1 or family_max < 1
                or family_cooldown < 0):
            raise ValueError("Invalid configured AutoResearch completion policy")
        return {
            "minimum_unique_strategies": MIN_UNIQUE_STRATEGIES,
            "minimum_unique_strategies_is_legacy_only": True,
            "target_mechanism_hypotheses": target,
            "early_stop_minimum_hypotheses": early,
            "plateau_rounds": plateau,
            "meaningful_gain_pp": meaningful_gain,
            "family_window_rounds": family_window,
            "family_max_in_window": family_max,
            "family_cooldown_rounds": family_cooldown,
            "baseline_counts_toward_minimum": False,
        }

    def load(self):
        if not self.state_path.exists():
            return None
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        version = state.get("version", 1)
        if version > SCHEMA_VERSION:
            raise ValueError(f"Unsupported AutoResearch state version: {version}")
        if version < 2:
            current = state.get("current") or {}
            if "manifest_a" in current or "manifest_b" in current:
                state["legacy_dual_current"] = current
                state["current"] = {
                    "manifest": None,
                    "fingerprint": None,
                    "plugin_files": list(current.get("plugin_files", [])),
                }
            state.setdefault("objective", {})["metric"] = "champion_acc"
        existing = state.get("strategy_progress") or {}
        proposed = list(existing.get("proposed_fingerprints", []))
        evaluated = list(existing.get("fingerprints", []))
        if version < SCHEMA_VERSION:
            reconstructed = self._reconstruct_progress_from_events()
            proposed.extend(reconstructed["proposed"])
            evaluated.extend(reconstructed["evaluated"])
        current = state.get("current") or {}
        current.setdefault("strategy_family", None)
        current.setdefault("hypothesis_id", None)
        current.setdefault("mechanism_key", None)
        state["current"] = current
        hypothesis_existing = state.get("hypothesis_progress") or {}
        hypothesis_proposed = list(
            hypothesis_existing.get("proposed_ids", []))
        hypothesis_evaluated = list(
            hypothesis_existing.get("evaluated_ids", []))
        if version < SCHEMA_VERSION and self.events_path.exists():
            for line in self.events_path.read_text(
                    encoding="utf-8").splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                hypothesis_id = event.get("hypothesis_id")
                if not hypothesis_id:
                    continue
                if event.get("event") == "challenger_recorded":
                    hypothesis_proposed.append(hypothesis_id)
                elif event.get("event") == "round_finished":
                    hypothesis_evaluated.append(hypothesis_id)
        hypothesis_proposed.append(current.get("hypothesis_id"))
        if state.get("round_idx", 0) >= FIRST_STRATEGY_ROUND_IDX:
            proposed.append(current.get("fingerprint"))
        self._ensure_plateau(state)
        state["version"] = SCHEMA_VERSION
        state["requirements"] = self._requirements(state.get("requirements"))
        state["strategy_progress"] = build_control_progress(
            proposed, evaluated)
        state["hypothesis_progress"] = build_hypothesis_progress(
            hypothesis_proposed, hypothesis_evaluated,
            state["requirements"]["target_mechanism_hypotheses"],
            state["requirements"]["early_stop_minimum_hypotheses"])
        return state

    def _ensure_plateau(self, state):
        plateau = state.setdefault("plateau", {})
        plateau.setdefault("completed_without_gain", 0)
        plateau.setdefault("last_strategy_family", None)
        best = state.get("best") or {}
        plateau.setdefault("last_meaningful_metric", best.get("metric"))
        plateau.setdefault(
            "mode",
            "mechanism_explore"
            if plateau["completed_without_gain"] >= self._requirements(
                state.get("requirements"))["plateau_rounds"]
            else "normal")
        plateau.setdefault("evaluated_mechanisms", [])
        plateau.setdefault("recent_mechanisms", [])
        plateau.setdefault("recent_families", [])
        plateau.setdefault("family_cooldowns", {})
        return plateau

    def _reconstruct_progress_from_events(self):
        if not self.events_path.exists():
            return {"proposed": [], "evaluated": []}
        proposed_by_round = {}
        finished_rounds = set()
        for line in self.events_path.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            round_idx = event.get("round_idx")
            if event.get("event") == "challenger_recorded" and round_idx is not None:
                fingerprint = event.get("fingerprint")
                if fingerprint and round_idx >= FIRST_STRATEGY_ROUND_IDX:
                    proposed_by_round[int(round_idx)] = fingerprint
            elif event.get("event") == "round_finished" and round_idx is not None:
                finished_rounds.add(int(round_idx))
        return {
            "proposed": list(proposed_by_round.values()),
            "evaluated": [
                fingerprint for round_idx, fingerprint in proposed_by_round.items()
                if round_idx in finished_rounds],
        }

    def save(self, state):
        self.root.mkdir(parents=True, exist_ok=True)
        state["updated_at"] = _now()
        temporary = self.state_path.with_suffix(
            f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(
            json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, self.state_path)
        return state

    def event(self, event_type, **payload):
        self.root.mkdir(parents=True, exist_ok=True)
        record = {"timestamp": _now(), "event": event_type, **payload}
        with self.events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def start(self, objective="", target=None):
        current = self.load()
        if current and current.get("status") in {"running", "pausing", "paused", "blocked"}:
            existing_protocol = current.get("protocol_hash")
            if self.protocol_hash and existing_protocol != self.protocol_hash:
                raise ValueError(
                    "Configured protocol_hash does not match the existing run; "
                    "use a new artifacts.root instead of resuming it")
            current["status"] = "running"
            current["resume_hint"] = "Resume from the recorded phase and active job."
            self.save(current)
            self.event("run_resumed", run_id=current["run_id"],
                       phase=current["phase"])
            return current

        now = _now()
        state = {
            "version": SCHEMA_VERSION,
            "run_id": now.replace(":", "").replace("+", "_") + "_" + uuid.uuid4().hex[:8],
            "status": "running",
            "phase": "bootstrap",
            "round_idx": 0,
            "started_at": now,
            "updated_at": now,
            "objective": {"description": objective, "metric": "champion_acc",
                          "target": target},
            "budget": {"max_rounds": None, "max_gpu_hours": None,
                       "max_failures": None, "max_disk_gb": None},
            "requirements": self._requirements(),
            "strategy_progress": build_control_progress([], []),
            "hypothesis_progress": build_hypothesis_progress(
                [], [], self._requirements()["target_mechanism_hypotheses"],
                self._requirements()["early_stop_minimum_hypotheses"]),
            "usage": {"rounds": 0, "failures": 0, "gpu_hours": 0.0},
            "active_job": None,
            "current": {"fingerprint": None, "manifest": None,
                        "plugin_files": [], "strategy_family": None,
                        "hypothesis_id": None, "mechanism_key": None},
            "best": None,
            "plateau": {"completed_without_gain": 0,
                        "last_strategy_family": None,
                        "last_meaningful_metric": None,
                        "mode": "normal", "recent_families": [],
                        "family_cooldowns": {},
                        "evaluated_mechanisms": [], "recent_mechanisms": []},
            "last_error": None,
            "resume_hint": (
                "Run fixed round 0, then test mechanism-level hypotheses; "
                "numeric variants must reuse the same Optuna study."),
        }
        if self.protocol_hash:
            state["protocol_hash"] = self.protocol_hash
        self.save(state)
        self.event("run_started", run_id=state["run_id"],
                   objective=state["objective"])
        return state

    def transition(self, phase, **updates):
        if phase not in PHASES:
            raise ValueError(f"Unknown AutoResearch phase: {phase}")
        state = self._require()
        state["phase"] = phase
        state["status"] = "running"
        state.update(updates)
        self.save(state)
        self.event("phase_started", run_id=state["run_id"],
                   round_idx=state["round_idx"], phase=phase)
        return state

    @staticmethod
    def _manifest_metadata(manifest):
        try:
            payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
        except (OSError, TypeError, json.JSONDecodeError):
            return None, None, None, None
        hypothesis = payload.get("research") or payload.get("hypothesis") or {}
        family = (
            hypothesis.get("family") if isinstance(hypothesis, dict) else None)
        family = family or payload.get("strategy_family")
        peft = payload.get("peft") or {}
        family = family or peft.get("component_name")
        hypothesis_id = (
            (hypothesis.get("hypothesis_id") or hypothesis.get("id"))
            if isinstance(hypothesis, dict) else None)
        hypothesis_id = hypothesis_id or payload.get("hypothesis_id")
        causal_variable = (
            hypothesis.get("causal_variable")
            if isinstance(hypothesis, dict) else None)
        component_names = {
            name: (payload.get(name) or {}).get("component_name")
            for name in (
                "peft", "augmentation", "optimization",
                "loss_regularization")}
        # Detection's head is a fifth first-class component.  Retain the
        # legacy nested lookup only so historical manifests remain readable.
        head = payload.get("detection_head") or (
            (payload.get("task") or {}).get("detection_head") or {})
        if head.get("component_name"):
            component_names[
                "detection_head" if payload.get("detection_head")
                else "task.detection_head"] = head["component_name"]
        mechanism_key = None
        if family and causal_variable and all(component_names.values()):
            canonical = json.dumps(
                {"components": component_names},
                sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            mechanism_key = hashlib.sha256(
                canonical.encode("utf-8")).hexdigest()[:12]
        return family, hypothesis_id, mechanism_key, causal_variable

    def set_current(self, manifest, fingerprint="", plugin_files=None,
                    strategy_family="", hypothesis_id=""):
        state = self._require()
        if state["round_idx"] < FIRST_STRATEGY_ROUND_IDX:
            raise ValueError("Round 0 is the fixed baseline and has no challenger")
        if not fingerprint:
            raise ValueError("Every challenger requires a non-empty fingerprint")
        progress = state["strategy_progress"]
        current_fingerprint = (state.get("current") or {}).get("fingerprint")
        if (fingerprint in progress["proposed_fingerprints"]
                and fingerprint != current_fingerprint):
            raise ValueError(
                f"Strategy fingerprint was already proposed: {fingerprint}")
        (inferred_family, inferred_hypothesis, mechanism_key,
         causal_variable) = self._manifest_metadata(manifest)
        if (strategy_family and inferred_family
                and strategy_family != inferred_family):
            raise ValueError(
                "--strategy-family must match research.family in the manifest")
        if (hypothesis_id and inferred_hypothesis
                and hypothesis_id != inferred_hypothesis):
            raise ValueError(
                "--hypothesis-id must match research.hypothesis_id")
        strategy_family = str(
            inferred_family or strategy_family or "").strip()
        hypothesis_id = str(
            inferred_hypothesis or hypothesis_id or "").strip()
        if not strategy_family:
            raise ValueError(
                "Every challenger requires a strategy family in the manifest "
                "or --strategy-family")
        if not hypothesis_id:
            raise ValueError(
                "Every challenger requires a causal hypothesis ID in the "
                "manifest or --hypothesis-id; numeric variants must REUSE_STUDY")
        hypothesis_progress = state.get("hypothesis_progress") or {}
        current_hypothesis = (
            (state.get("current") or {}).get("hypothesis_id"))
        if (hypothesis_id in hypothesis_progress.get("proposed_ids", [])
                and hypothesis_id != current_hypothesis):
            raise ValueError(
                f"Hypothesis {hypothesis_id!r} was already proposed; "
                "REUSE_STUDY instead of creating a new outer round")
        plateau = self._ensure_plateau(state)
        current_mechanism = (
            (state.get("current") or {}).get("mechanism_key"))
        if (mechanism_key
                and mechanism_key in plateau["evaluated_mechanisms"]
                and mechanism_key != current_mechanism):
            raise ValueError(
                "This structural mechanism was already evaluated; extend its "
                "persistent Optuna study instead of creating an outer round")
        if (fingerprint != current_fingerprint
                and plateau["mode"] == "mechanism_explore"
                and plateau["recent_families"].count(strategy_family) >= 2):
            raise ValueError(
                "mechanism_explore requires a family used at most once in the "
                f"recent {self._requirements(state.get('requirements'))['family_window_rounds']}-round window")
        if (fingerprint != current_fingerprint
                and plateau["mode"] == "mechanism_explore"
                and not mechanism_key):
            raise ValueError(
                "mechanism_explore requires a readable manifest with research."
                "causal_variable and all four component names")
        blocked_through = plateau["family_cooldowns"].get(strategy_family)
        if (fingerprint != current_fingerprint and blocked_through is not None
                and state["round_idx"] <= int(blocked_through)):
            raise ValueError(
                f"Strategy family {strategy_family!r} is cooling down through "
                f"round {int(blocked_through)}")
        state["current"] = {
            "manifest": manifest,
            "fingerprint": fingerprint,
            "plugin_files": list(plugin_files or []),
            "strategy_family": strategy_family,
            "hypothesis_id": hypothesis_id,
            "mechanism_key": mechanism_key,
            "causal_variable": causal_variable,
        }
        state["strategy_progress"] = build_control_progress(
            progress["proposed_fingerprints"] + [fingerprint],
            progress["fingerprints"])
        requirements = self._requirements(state.get("requirements"))
        state["hypothesis_progress"] = build_hypothesis_progress(
            list(hypothesis_progress.get("proposed_ids", []))
            + [hypothesis_id],
            hypothesis_progress.get("evaluated_ids", []),
            requirements["target_mechanism_hypotheses"],
            requirements["early_stop_minimum_hypotheses"])
        self.save(state)
        self.event(
            "challenger_recorded", run_id=state["run_id"],
            round_idx=state["round_idx"], **state["current"])
        return state

    def set_job(self, pid, command, log, fingerprint=""):
        state = self._require()
        current_fingerprint = (state.get("current") or {}).get("fingerprint")
        if (state["round_idx"] >= FIRST_STRATEGY_ROUND_IDX
                and not current_fingerprint):
            raise ValueError(
                "Record the challenger manifest and fingerprint before its job")
        if fingerprint and current_fingerprint and fingerprint != current_fingerprint:
            raise ValueError(
                "Job fingerprint does not match the current challenger")
        state["phase"] = "execute"
        state["active_job"] = {
            "pid": int(pid), "command": command, "log": log,
            "fingerprint": current_fingerprint or fingerprint,
            "started_at": _now(),
        }
        self.save(state)
        self.event("job_launched", run_id=state["run_id"], **state["active_job"])
        return state

    @staticmethod
    def _read_json(path, label):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EvidenceValidationError(
                f"Could not read {label} evidence {path}: {exc}") from exc

    @staticmethod
    def _existing_path(value, label):
        if not value:
            raise EvidenceValidationError(f"Missing {label} evidence path")
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise EvidenceValidationError(f"Missing {label} evidence: {path}")
        return path

    @staticmethod
    def _sha256(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def _evidence_values_equal(manifest_value, normalized_value):
        try:
            if isinstance(normalized_value, bool):
                if isinstance(manifest_value, str):
                    return manifest_value.strip().lower() in {
                        "true", "1", "yes", "on"} if normalized_value else (
                            manifest_value.strip().lower() in {
                                "false", "0", "no", "off"})
                return bool(manifest_value) is normalized_value
            if isinstance(normalized_value, int):
                return int(manifest_value) == normalized_value
            if isinstance(normalized_value, float):
                return float(manifest_value) == normalized_value
        except (TypeError, ValueError):
            return False
        return manifest_value == normalized_value

    def _manifest_fingerprint(self, path, proposal):
        payload = self._read_json(path, "challenger manifest")
        base_spaces = ("peft", "augmentation", "optimization",
                       "loss_regularization")
        # New detection manifests expose the head alongside the reusable
        # spaces.  Old nested-head manifests take the compatibility branch
        # below and retain their historical fingerprint.
        is_new_detection = "detection_head" in payload
        spaces = base_spaces + (("detection_head",) if is_new_detection else ())
        components = {}
        parameters = {}
        manifest_search_schema = {}
        explicit_schema = False
        proposal_components = proposal.get("components") or {}
        proposal_subspaces = proposal.get("subspaces") or {}
        implementation_ids = proposal.get("implementation_ids") or {}
        # Classification requires four implementation IDs; detection requires
        # those four plus its first-class head implementation.
        if not set(spaces) <= set(implementation_ids):
            raise EvidenceValidationError(
                f"Proposal evidence lacks implementation IDs for {list(spaces)}")
        for space in spaces:
            section = payload.get(space) or {}
            component = section.get("component_name")
            fixed = section.get("fixed_parameters")
            if not component or not isinstance(fixed, list):
                raise EvidenceValidationError(
                    f"Manifest has invalid {space} evidence")
            values = {}
            for item in fixed:
                if not isinstance(item, dict) or set(item) != {"name", "value"}:
                    raise EvidenceValidationError(
                        f"Manifest has invalid {space} fixed parameters")
                values[item["name"]] = item["value"]
            if "tunable_parameters" in section:
                explicit_schema = True
                tunable = section.get("tunable_parameters")
                if not isinstance(tunable, list):
                    raise EvidenceValidationError(
                        f"Manifest has invalid {space} tunable parameters")
                for item in tunable:
                    if (not isinstance(item, dict)
                            or set(item) != {"name", "distribution"}):
                        raise EvidenceValidationError(
                            f"Manifest has invalid {space} tunable parameter")
                    distribution = dict(item["distribution"])
                    kind = distribution.get("type")
                    if kind in {"bool", "categorical"}:
                        normalized = {
                            "type": "categorical",
                            "choices": (
                                [False, True] if kind == "bool"
                                else list(distribution.get("choices", [])))}
                    elif kind in {"float", "int"}:
                        normalized = {
                            "type": kind,
                            "low": distribution.get("low"),
                            "high": distribution.get("high"),
                            "log": bool(distribution.get("log", False)),
                        }
                        # Mirror four_space_strategy_proposer._distribution_from_spec,
                        # which omits "step" when it is None.
                        if distribution.get("step") is not None:
                            normalized["step"] = distribution["step"]
                    else:
                        raise EvidenceValidationError(
                            f"Manifest has invalid {space} distribution type")
                    manifest_search_schema[item["name"]] = normalized
            if proposal_components.get(space) != component:
                raise EvidenceValidationError(
                    f"Manifest {space} component disagrees with summary")
            proposal_values = (
                (proposal_subspaces.get(space) or {}).get("parameters") or {})
            if any(
                    name not in proposal_values
                    or not self._evidence_values_equal(
                        value, proposal_values[name])
                    for name, value in values.items()):
                raise EvidenceValidationError(
                    f"Manifest {space} parameters disagree with summary")
            components[space] = component
            parameters[space] = proposal_values
        if is_new_detection:
            task_metadata = payload.get("task") or {}
            if task_metadata != {"plugin": "object_detection"}:
                raise EvidenceValidationError(
                    "Detection manifest has invalid task metadata")
            if proposal.get("task") != task_metadata:
                raise EvidenceValidationError(
                    "Manifest task evidence disagrees with summary")
            parameters["task"] = task_metadata
        else:
            # Compatibility path for manifests created before detection_head
            # became a first-class fifth component.
            task_section = payload.get("task") or {}
            head = task_section.get("detection_head") or {}
            if head:
                head_name = head.get("component_name")
                if not head_name or "task.detection_head" not in implementation_ids:
                    raise EvidenceValidationError(
                        "Manifest task evidence lacks the head implementation")
                fixed = head.get("fixed_parameters")
                if not isinstance(fixed, list):
                    raise EvidenceValidationError(
                        "Manifest has invalid task fixed parameters")
                head_fixed = {}
                for item in fixed:
                    if not isinstance(item, dict) or set(item) != {"name", "value"}:
                        raise EvidenceValidationError(
                            "Manifest has invalid task fixed parameter")
                    head_fixed[item["name"]] = item["value"]
                head_tunable = {}
                if "tunable_parameters" in head:
                    tunable = head.get("tunable_parameters")
                    if not isinstance(tunable, list):
                        raise EvidenceValidationError(
                            "Manifest has invalid task tunable parameters")
                    for item in tunable:
                        if (not isinstance(item, dict)
                                or set(item) != {"name", "distribution"}):
                            raise EvidenceValidationError(
                                "Manifest has invalid task tunable parameter")
                        distribution = dict(item["distribution"])
                        kind = distribution.get("type")
                        if kind in {"bool", "categorical"}:
                            normalized = {
                                "type": "categorical",
                                "choices": (
                                    [False, True] if kind == "bool"
                                    else list(distribution.get("choices", [])))}
                        elif kind in {"float", "int"}:
                            normalized = {
                                "type": kind,
                                "low": distribution.get("low"),
                                "high": distribution.get("high"),
                                "log": bool(distribution.get("log", False)),
                            }
                            if distribution.get("step") is not None:
                                normalized["step"] = distribution["step"]
                        else:
                            raise EvidenceValidationError(
                                f"Manifest has invalid task distribution type")
                        head_tunable[item["name"]] = normalized
                task_metadata = {
                    "plugin": task_section.get("plugin"),
                    "detection_head": head_name,
                    "fixed_parameters": head_fixed,
                    "tunable_parameters": head_tunable,
                }
                if proposal.get("task") != task_metadata:
                    raise EvidenceValidationError(
                        "Manifest task evidence disagrees with summary")
                components["task.detection_head"] = head_name
                parameters["task"] = task_metadata
                manifest_search_schema.update(head_tunable)
        proposal_schema = proposal.get("search_space_schema") or {}
        if explicit_schema and manifest_search_schema != proposal_schema:
            raise EvidenceValidationError(
                "Manifest tunable parameters disagree with summary")
        canonical_payload = {
            "components": components,
            "parameters": parameters,
            "implementation_ids": implementation_ids,
        }
        if explicit_schema:
            canonical_payload["tunable_parameters"] = proposal_schema
        canonical = json.dumps(
            canonical_payload, sort_keys=True, separators=(",", ":"),
            ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

    def _validate_round_evidence(
            self, state, metric, failed, round_summary=None, analysis=None,
            research_memory=None):
        round_idx = int(state["round_idx"])
        directory = (
            self.root / "runs" / state["run_id"] / f"round_{round_idx:03d}")
        summary_path = self._existing_path(
            round_summary or directory / "round_summary.json", "round summary")
        analysis_path = self._existing_path(
            analysis or directory / "analysis.md", "round analysis")
        memory_path = self._existing_path(
            research_memory or directory.parent / "research_memory.json",
            "research memory")
        if not analysis_path.read_text(encoding="utf-8").strip():
            raise EvidenceValidationError("Round analysis evidence is empty")

        recorded = self._read_json(summary_path, "round summary")
        memory = self._read_json(memory_path, "research memory")
        if int(recorded.get("round_idx", -1)) != round_idx:
            raise EvidenceValidationError("Round summary index does not match state")
        summary_failed = recorded.get("status") == "failed"
        if bool(failed) != summary_failed:
            raise EvidenceValidationError("Failure flag does not match round summary")
        matches = [
            item for item in memory.get("rounds", [])
            if int(item.get("round_idx", -1)) == round_idx]
        if len(matches) != 1:
            raise EvidenceValidationError(
                "Research memory must contain exactly one matching round")
        memory_round = matches[0]
        if (memory_round.get("status") == "failed") != bool(failed):
            raise EvidenceValidationError(
                "Research-memory status disagrees with finish")

        fingerprint = (state.get("current") or {}).get("fingerprint")
        manifest_path = None
        if round_idx >= FIRST_STRATEGY_ROUND_IDX:
            summary_proposal = (
                ((recorded.get("challenger") or {}).get("proposal") or {}))
            memory_proposal = (
                ((memory_round.get("challenger") or {}).get("proposal") or {}))
            if summary_proposal.get("fingerprint") != fingerprint:
                raise EvidenceValidationError(
                    "Round-summary fingerprint does not match state")
            if memory_proposal.get("fingerprint") != fingerprint:
                raise EvidenceValidationError(
                    "Research-memory fingerprint does not match state")
            manifest_path = self._existing_path(
                state["current"].get("manifest"), "challenger manifest")
            if self._manifest_fingerprint(
                    manifest_path, summary_proposal) != fingerprint:
                raise EvidenceValidationError(
                    "Manifest fingerprint does not match state")
            archived_manifest = summary_proposal.get("manifest_path")
            if archived_manifest:
                archived_path = self._existing_path(
                    archived_manifest, "summary challenger manifest")
                if self._manifest_fingerprint(
                        archived_path, summary_proposal) != fingerprint:
                    raise EvidenceValidationError(
                        "Summary manifest fingerprint does not match state")

        if failed:
            if metric is not None:
                raise EvidenceValidationError(
                    "Failed rounds cannot record a metric")
            if not str(
                    recorded.get("error") or memory_round.get("error") or ""
                    ).strip():
                raise EvidenceValidationError(
                    "Failed round evidence requires an error")
        else:
            try:
                finish_metric = float(metric)
            except (TypeError, ValueError) as exc:
                raise EvidenceValidationError(
                    "Successful round evidence requires a finite metric"
                ) from exc
            if not math.isfinite(finish_metric):
                raise EvidenceValidationError(
                    "Successful round evidence requires a finite metric")
            champion = memory.get("champion") or {}
            try:
                champion_metric = float(champion["accuracy"])
            except (KeyError, TypeError, ValueError) as exc:
                raise EvidenceValidationError(
                    "Research memory has no valid champion accuracy") from exc
            if abs(finish_metric - champion_metric) > 1e-6:
                raise EvidenceValidationError(
                    "Finish metric does not match research-memory champion")
            challenger = recorded.get("challenger") or {}
            self._existing_path(
                challenger.get("checkpoint"),
                "independent challenger checkpoint")
            self._existing_path(
                champion.get("checkpoint"), "champion checkpoint")

        paths = {
            "round_summary": summary_path,
            "analysis": analysis_path,
            "research_memory": memory_path,
        }
        if manifest_path is not None:
            paths["manifest"] = manifest_path
        return {
            "validated_at": _now(),
            "paths": {name: str(path) for name, path in paths.items()},
            "sha256": {
                name: self._sha256(path) for name, path in paths.items()},
        }

    def _update_exploration_state(
            self, state, finished_round, metric, failed, strategy_family,
            mechanism_key):
        plateau = self._ensure_plateau(state)
        if finished_round < FIRST_STRATEGY_ROUND_IDX:
            if not failed and metric is not None:
                plateau["last_meaningful_metric"] = float(metric)
            return

        anchor = plateau.get("last_meaningful_metric")
        meaningful_gain = (
            not failed and metric is not None and
            (anchor is None or
             float(metric) >= float(anchor) + self._requirements(
                 state.get("requirements"))["meaningful_gain_pp"]))
        if meaningful_gain:
            plateau["completed_without_gain"] = 0
            plateau["last_meaningful_metric"] = float(metric)
        else:
            plateau["completed_without_gain"] += 1
        plateau["mode"] = (
            "mechanism_explore"
            if plateau["completed_without_gain"] >= self._requirements(
                state.get("requirements"))["plateau_rounds"]
            else "normal")

        if mechanism_key:
            evaluated_mechanisms = list(
                plateau.get("evaluated_mechanisms", []))
            evaluated_mechanisms.append(mechanism_key)
            plateau["evaluated_mechanisms"] = sorted(
                set(evaluated_mechanisms))
            recent_mechanisms = list(
                plateau.get("recent_mechanisms", []))
            recent_mechanisms.append(mechanism_key)
            plateau["recent_mechanisms"] = recent_mechanisms[
                -self._requirements(state.get("requirements"))["family_window_rounds"]:]

        family = strategy_family or "unknown"
        if family == "unknown":
            return
        recent = list(plateau.get("recent_families", []))
        recent.append(family)
        requirements = self._requirements(state.get("requirements"))
        recent = recent[-requirements["family_window_rounds"]:]
        plateau["recent_families"] = recent
        plateau["last_strategy_family"] = family
        if recent.count(family) >= requirements["family_max_in_window"]:
            plateau["family_cooldowns"][family] = (
                finished_round + requirements["family_cooldown_rounds"])

    def finish_round(self, metric=None, summary="", failed=False,

                     validate_evidence=False, round_summary=None, analysis=None,
                     research_memory=None):
        state = self._require()
        finished_round = state["round_idx"]
        current = state.get("current") or {}
        fingerprint = current.get("fingerprint")
        strategy_family = current.get("strategy_family")
        hypothesis_id = current.get("hypothesis_id")
        mechanism_key = current.get("mechanism_key")
        if finished_round >= FIRST_STRATEGY_ROUND_IDX and not fingerprint:
            raise ValueError(
                "AutoResearch rounds require a recorded unique strategy "
                "fingerprint before finish-round")
        evidence = None
        if validate_evidence:
            evidence = self._validate_round_evidence(
                state, metric, failed, round_summary, analysis, research_memory)
        state["active_job"] = None
        state["usage"]["rounds"] += 1
        if failed:
            state["usage"]["failures"] += 1
            state["last_error"] = summary
        elif metric is not None:
            metric = float(metric)
            previous = state.get("best")
            if previous is None or metric > previous["metric"]:
                state["best"] = {"round_idx": finished_round,
                                 "metric": metric, "summary": summary}
        self._update_exploration_state(
            state, finished_round, metric, failed, strategy_family,
            mechanism_key)
        progress = state["strategy_progress"]
        evaluated = list(progress["fingerprints"])
        if fingerprint:
            evaluated.append(fingerprint)
        state["strategy_progress"] = build_control_progress(
            progress["proposed_fingerprints"], evaluated)
        hypothesis_progress = state.get("hypothesis_progress") or {}
        evaluated_hypotheses = list(
            hypothesis_progress.get("evaluated_ids", []))
        if hypothesis_id:
            evaluated_hypotheses.append(hypothesis_id)
        requirements = self._requirements(state.get("requirements"))
        state["hypothesis_progress"] = build_hypothesis_progress(
            hypothesis_progress.get("proposed_ids", []),
            evaluated_hypotheses, requirements["target_mechanism_hypotheses"],
            requirements["early_stop_minimum_hypotheses"])
        state["current"] = {
            "fingerprint": None, "manifest": None, "plugin_files": [],
            "strategy_family": None, "hypothesis_id": None,
            "mechanism_key": None, "causal_variable": None}
        state["round_idx"] += 1
        state["phase"] = "next"
        remaining = state["hypothesis_progress"]["remaining_to_target"]
        if state["plateau"]["mode"] == "mechanism_explore":
            state["resume_hint"] = (
                "Accuracy has plateaued; propose a new mechanism family, not "
                f"another numeric refinement. {remaining} mechanism hypotheses "
                "remain to the default target.")
        else:
            state["resume_hint"] = (
                "Review evidence and design the next mechanism hypothesis; "
                f"{remaining} remain to the default target.")
        if evidence is not None:
            state["last_evidence"] = evidence
        self.save(state)
        self.event("round_finished", run_id=state["run_id"],
                   round_idx=finished_round, metric=metric,
                   failed=failed, summary=summary, fingerprint=fingerprint,
                   strategy_family=strategy_family, evidence=evidence,
                   hypothesis_id=hypothesis_id,
                   evaluated_unique=state["strategy_progress"]["evaluated_unique"])
        return state

    def set_status(self, status, reason=""):
        if status not in STATUSES:
            raise ValueError(f"Unknown AutoResearch status: {status}")
        state = self._require()
        progress = state["strategy_progress"]
        hypotheses = state.get("hypothesis_progress") or {}
        hypothesis_count = int(hypotheses.get("evaluated_unique", 0))
        requirements = self._requirements(state.get("requirements"))
        evidence_saturated = (
            hypothesis_count >= requirements["early_stop_minimum_hypotheses"]
            and state.get("plateau", {}).get("mode") == "mechanism_explore")
        research_complete = (
            hypotheses.get("target_met", False) or evidence_saturated
            or progress["minimum_met"])
        if status == "completed" and not research_complete:
            raise ValueError(
                "Cannot complete AutoResearch yet: evaluate "
                f"{requirements['target_mechanism_hypotheses']} mechanism hypotheses, or at "
                f"least {requirements['early_stop_minimum_hypotheses']} followed by a "
                f"{requirements['plateau_rounds']}-hypothesis plateau")
        state["status"] = status
        state["resume_hint"] = reason
        self.save(state)
        self.event("status_changed", run_id=state["run_id"],
                   status=status, reason=reason)
        return state

    def _require(self):
        state = self.load()
        if state is None:
            raise RuntimeError("No AutoResearch run exists; call start first")
        return state
