"""TaskSpec-driven orchestration around the existing training engine."""

from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import yaml

from engine.agent_contracts import contract_snapshot
from engine.config import config_hash
from engine.diagnosis import (
    finalize_diagnosis,
    write_diagnostic_request,
    write_strategy_request,
)
from engine.grounding import (
    build_preflight_report,
    finalize_grounding_report,
    write_grounding_request,
)
from engine.memory import ResearchMemory
from engine.monitoring import run_managed_process
from engine.proposer import load_composite_manifest
from engine.stop_policy import evaluate_stop_policy
from engine.research_space import (
    finalize_expansion,
    next_expansion_id,
    write_expansion_request,
)
from engine.strategy_plan import load_strategy_plan
from engine.task_spec import compile_task_spec, load_task_spec, persist_compiled_protocol
from engine.workflow_state import WorkflowStateStore
from engine.metrics import metric_value


class WorkflowError(RuntimeError):
    pass


class AutoResearchWorkflow:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.store = WorkflowStateStore(self.root)

    @classmethod
    def initialize(cls, task_spec_path: str | Path):
        spec, baseline, protocol = compile_task_spec(task_spec_path)
        workflow = cls(protocol["artifacts"]["root"])
        state = workflow.store.initialize(spec, baseline, protocol)
        protocol_path, spec, baseline, protocol = persist_compiled_protocol(task_spec_path)
        workflow.store.transition("preflight")
        preflight = build_preflight_report(spec, baseline, protocol)
        grounding_request = write_grounding_request(
            workflow.root, spec, baseline, protocol, preflight)
        if preflight["status"] != "passed":
            failed = [name for name, passed in preflight["checks"].items() if not passed]
            workflow.store.transition(
                "failed", status="blocked", last_error=f"Preflight failed: {failed}",
                last_request=str(grounding_request))
        else:
            workflow.store.transition(
                "grounding_analysis", status="running",
                last_request=str(grounding_request),
                resolved_protocol=str(protocol_path))
        return workflow

    def _inputs(self):
        state = self.store.load()
        if state is None:
            raise WorkflowError(f"No workflow state under {self.root}")
        spec = load_task_spec(self.root / "task_spec.yaml")
        protocol = yaml.safe_load(
            (self.root / "resolved_protocol.yaml").read_text(encoding="utf-8")) or {}
        # The persisted protocol omits its own hash; recompute it exactly as
        # the config loader does so consumers see the frozen value, and refuse
        # a file that no longer matches the run root.
        protocol["protocol_hash"] = config_hash(protocol)
        if protocol["protocol_hash"] != state.get("protocol_hash"):
            raise WorkflowError(
                "resolved_protocol.yaml no longer matches the frozen protocol hash")
        if (spec.get("ablation", {}) != protocol.get("ablation", {})):
            raise WorkflowError("Frozen stream policy changed; use a new run root")
        if protocol.get("contracts") != contract_snapshot():
            raise WorkflowError(
                "Agent/Skill contracts changed after initialization; start a new run root")
        if "task_contract" in protocol:
            from tasks.registry import task_contract
            if protocol["task_contract"] != task_contract(protocol["task"]["plugin"]):
                raise WorkflowError("Task/adapter contracts changed; start a new run root")
        return state, spec, protocol

    def _memory(self) -> ResearchMemory:
        return ResearchMemory(str(self.root / "research_memory.json"))

    @staticmethod
    def _research_space(state: dict) -> dict:
        return state.setdefault("research_space", {
            "mode": "exploration", "expansion_cycles": 0,
            "cycle_start_completed": 0, "active_expansion": None,
            "history": [],
        })

    @staticmethod
    def _assert_new_strategy(proposal, memory: ResearchMemory):
        """Reject numeric rebrands before they can allocate another outer EXP."""
        if proposal.strategy_mode != "new":
            raise WorkflowError(
                "run-round creates a new outer EXP and cannot execute a "
                "continuation. Continue the parent Optuna study before its "
                "diagnostic handoff; do not create another strategy round.")
        if proposal.strategy_family in memory.evaluated_strategy_families():
            raise WorkflowError(
                f"Strategy family {proposal.strategy_family!r} was already "
                "evaluated. Numeric refinement must remain in that family's "
                "original Optuna study, not become a new outer EXP.")
        if proposal.mechanism_key in memory.evaluated_mechanism_keys():
            raise WorkflowError(
                "This structural mechanism was already evaluated. Reuse its "
                "original Optuna study for continuation rather than creating "
                "a new strategy round.")

    def submit_grounding(self, report: str | Path):
        state, spec, protocol = self._inputs()
        if state["phase"] != "grounding_analysis":
            raise WorkflowError(
                f"Grounding report cannot be submitted from {state['phase']!r}")
        preflight = json.loads(
            (self.root / "preflight_report.json").read_text(encoding="utf-8"))
        if preflight.get("status") != "passed":
            raise WorkflowError("Grounding cannot pass while preflight is blocked")
        yaml_path, _ = finalize_grounding_report(
            self.root, spec, protocol, report)
        return self.store.transition(
            "baseline_ready", status="running", last_report=str(yaml_path))

    def _assert_budget(self, state: dict, spec: dict, include_round_limit=True):
        if float(state.get("gpu_hours", 0.0)) >= float(spec["compute"]["max_gpu_hours"]):
            self.store.transition("stopped", status="budget_exhausted",
                                  last_error="GPU-hour budget exhausted")
            raise WorkflowError("GPU-hour budget exhausted")
        if int(state.get("failures", 0)) >= int(spec["stopping"].get("max_failures", 3)):
            self.store.transition("stopped", status="budget_exhausted",
                                  last_error="Failure budget exhausted")
            raise WorkflowError("Failure budget exhausted")
        completed = len(state.get("completed_challengers", []))
        if (include_round_limit and completed >= int(
                spec["stopping"]["max_completed_challenger_rounds"])):
            self.store.transition("stopped", status="budget_exhausted",
                                  last_error="Challenger round budget exhausted")
            raise WorkflowError("Challenger round budget exhausted")

    def _command(self, manifest: Path | None = None) -> tuple[list[str], dict]:
        _, spec, _ = self._inputs()
        gpus = int(spec["compute"].get("gpus_per_trial", 0))
        entry = str((Path(__file__).resolve().parent.parent / "run_experiment.py"))
        config = str(self.root / "resolved_protocol.yaml")
        if gpus > 1:
            command = [sys.executable, "-m", "torch.distributed.run",
                       f"--nproc_per_node={gpus}", entry]
        else:
            command = [sys.executable, entry]
        command += ["--config", config, "--mode", "champion_challenger"]
        if manifest is not None:
            command += ["--strategy_manifest", str(manifest)]
        environment = {}
        if manifest is not None:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            plugins = [str((manifest.parent / item).resolve())
                       for item in payload.get("plugins", [])]
            environment["AUTORESEARCH_PLUGIN_ALLOWLIST"] = json.dumps(plugins)
        else:
            # An empty allowlist prevents stale generated plugins from running
            # during the immutable baseline experiment.
            environment["AUTORESEARCH_PLUGIN_ALLOWLIST"] = "[]"
        return command, environment

    def _record_from_memory(self, expected_round: int, poll_seconds: float = 30):
        state, spec, protocol = self._inputs()
        memory = self._memory().data
        matches = [item for item in memory.get("rounds", [])
                   if int(item.get("round_idx", -1)) == expected_round]
        if len(matches) != 1:
            raise WorkflowError(
                f"Expected exactly one completed memory record for EXP-{expected_round:03d}")
        entry = matches[0]
        if entry.get("status") == "failed":
            state["failures"] = int(state.get("failures", 0)) + 1
            state["last_error"] = entry.get("error")
            self.store.save(state)
            return self.store.transition("failed", status="blocked")
        champion = memory.get("champion")
        state["champion"] = champion
        state["next_experiment"] = expected_round + 1
        if expected_round == 0:
            expected = {
                key: value for key, value in (protocol.get("baseline") or {}).items()
                if key not in {"id", "mode", "finetune_candidates"}}
            runtime_names = {"min_size": "det_min_size", "max_size": "det_max_size"}
            expected = {runtime_names.get(key, key): value
                        for key, value in expected.items()}
            actual = dict((entry.get("challenger") or {}).get("params") or {})
            mismatches = {}
            for key, value in expected.items():
                actual_value = actual.get(key)
                if key == "finetune" and actual_value is not None:
                    equal = Path(str(actual_value)).resolve() == Path(str(value)).resolve()
                else:
                    equal = actual_value == value
                if not equal:
                    mismatches[key] = {"expected": value, "actual": actual_value}
            audit = {
                "status": "passed" if not mismatches else "failed",
                "baseline_hash": protocol.get("baseline_hash"),
                "expected": expected, "actual": actual, "mismatches": mismatches,
                "optuna": False, "strategy_agent": False, "collaboration": False,
            }
            experiment_dir = self.root / "experiments" / "EXP-000"
            experiment_dir.mkdir(parents=True, exist_ok=True)
            (experiment_dir / "execution_audit.json").write_text(
                json.dumps(audit, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            if mismatches:
                raise WorkflowError(
                    f"EXP-000 did not consume the frozen BaselineSpec: {sorted(mismatches)}")
            state["baseline"] = copy.deepcopy(entry.get("challenger"))
        else:
            completed = list(state.get("completed_challengers", []))
            if expected_round not in [item["round_idx"] for item in completed]:
                completed.append({"round_idx": expected_round,
                                  "metric": metric_value(entry["challenger"])})
            state["completed_challengers"] = completed
            research_space = self._research_space(state)
            active = research_space.get("active_expansion")
            if active:
                proposal = ((entry.get("challenger") or {}).get("proposal") or {})
                research = proposal.get("research") or {}
                family = research.get("strategy_family") or research.get("family")
                if family in active.get("remaining_families", []):
                    active["remaining_families"].remove(family)
                    active.setdefault("consumed_families", []).append({
                        "strategy_family": family,
                        "experiment_id": f"EXP-{expected_round:03d}",
                    })
                if not active.get("remaining_families"):
                    research_space["mode"] = "expanded_space_exhausted"
        self.store.save(state)
        # Diagnosis is a standing phase: emit the Diagnostic Agent request and
        # wait for its analysis (submitted with ``autoresearch.py diagnose
        # --report``). The controller then applies the deterministic decision.
        request_path = write_diagnostic_request(
            self.root, state, spec, protocol, memory)
        return self.store.transition(
            "diagnosis", status="running", last_request=str(request_path))

    def run_baseline(self, poll_seconds: float = 60.0):
        state, spec, _ = self._inputs()
        self._assert_budget(state, spec, include_round_limit=False)
        if state.get("active_job"):
            raise WorkflowError(
                f"A managed job is already active: {state['active_job']}")
        if state["phase"] not in {"baseline_ready", "baseline_running", "failed"}:
            raise WorkflowError(f"Baseline cannot run from phase {state['phase']!r}")
        if state["phase"] == "failed" and state.get("baseline") is not None:
            raise WorkflowError("EXP-000 is already verified; use run-round for challengers")
        if self._memory().get_next_round_idx() != 0:
            return self._record_from_memory(0, poll_seconds)
        experiment = self.root / "experiments" / "EXP-000"
        experiment.mkdir(parents=True, exist_ok=True)
        command, environment = self._command()
        result = run_managed_process(
            command, Path(__file__).resolve().parent.parent,
            experiment / "training.log", int(spec["compute"].get("gpus_per_trial", 0)),
            self.store, "EXP-000", poll_seconds, env=environment,
            timeout_seconds=float(spec["compute"].get(
                "job_timeout_minutes", 0) or 0) * 60 or None)
        if result.returncode != 0:
            state = self.store.load()
            state["failures"] = int(state.get("failures", 0)) + 1
            state["last_error"] = f"EXP-000 process exited {result.returncode}"
            self.store.save(state)
            self.store.transition("failed", status="blocked")
            raise WorkflowError(f"EXP-000 failed; see {result.log_path}")
        return self._record_from_memory(0, poll_seconds)

    def prepare_strategy(self) -> Path:
        state, spec, protocol = self._inputs()
        self._assert_budget(state, spec)
        if state["phase"] != "awaiting_strategy":
            raise WorkflowError(f"Strategy request cannot be prepared from {state['phase']!r}")
        if state.get("baseline") is None:
            raise WorkflowError("EXP-000 baseline has not been verified")
        path = write_strategy_request(
            self.root, state, spec, protocol, self._memory().data)
        self.store.transition("strategy_ready", strategy_request=str(path))
        return path

    def run_challenger(self, manifest: str | Path, strategy_plan: str | Path,
                       poll_seconds: float = 60.0):
        state, spec, _ = self._inputs()
        self._assert_budget(state, spec)
        if state.get("active_job"):
            raise WorkflowError(
                f"A managed job is already active: {state['active_job']}")
        if state["phase"] not in {"strategy_ready", "strategy_verification", "failed"}:
            raise WorkflowError(f"Challenger cannot run from phase {state['phase']!r}")
        if state.get("baseline") is None:
            raise WorkflowError("A verified EXP-000 baseline is required")
        round_idx = int(state["next_experiment"])
        if round_idx < 1:
            raise WorkflowError("Strategy Agent is forbidden from EXP-000")
        self.store.transition("strategy_verification")
        source_manifest = Path(manifest).resolve()
        source_payload = json.loads(source_manifest.read_text(encoding="utf-8"))
        if "plugins" not in source_payload:
            raise WorkflowError(
                "TaskSpec workflows require an explicit plugins list (use [] for built-ins)")
        proposal = load_composite_manifest(str(manifest), agent_label="strategy_agent")
        configured_task = self._inputs()[2]["task"]["plugin"]
        manifest_task = (proposal.task_metadata or {}).get("plugin", "image_classification")
        if manifest_task != configured_task:
            raise WorkflowError("Manifest task does not match frozen protocol")
        experiment_id = f"EXP-{round_idx:03d}"
        plan = load_strategy_plan(
            strategy_plan, experiment_id, proposal.research_metadata or {})
        active_expansion = self._research_space(state).get("active_expansion")
        controlled_trials = None
        if active_expansion:
            plan_space = plan.get("research_space")
            if not isinstance(plan_space, dict):
                raise WorkflowError(
                    "An expanded-space strategy requires strategy_plan.research_space")
            if plan_space.get("expansion_id") != active_expansion["expansion_id"]:
                raise WorkflowError("Strategy Plan does not cite the active expansion_id")
            if proposal.strategy_family not in active_expansion.get(
                    "remaining_families", []):
                raise WorkflowError(
                    "Strategy family is not approved or was already consumed in this expansion")
            required = active_expansion["experiment_requirements"]
            if required.get("controlled_contrast", {}).get("enabled") is True:
                contrast = plan_space.get("controlled_contrast")
                if not isinstance(contrast, dict) or contrast.get("enabled") is not True:
                    raise WorkflowError("Strategy Plan must preserve the controlled contrast")
                for key in ("control", "treatment", "single_difference"):
                    if not str(contrast.get(key, "")).strip():
                        raise WorkflowError(f"controlled_contrast.{key} is required")
                control = contrast.get("control_parameters")
                treatment = contrast.get("treatment_parameters")
                if not isinstance(control, dict) or not isinstance(treatment, dict):
                    raise WorkflowError(
                        "Controlled contrast requires control_parameters and "
                        "treatment_parameters mappings")
                tunable = set(proposal.search_space or {})
                if not tunable or set(control) != tunable or set(treatment) != tunable:
                    raise WorkflowError(
                        "Both contrast arms must pin every tunable manifest parameter")
                differences = [key for key in tunable
                               if control[key] != treatment[key]]
                if len(differences) != 1:
                    raise WorkflowError(
                        "Controlled contrast arms must differ in exactly one parameter")
                for arm_name, arm in (("control", control), ("treatment", treatment)):
                    for name, value in arm.items():
                        distribution = proposal.search_space[name]
                        try:
                            internal = distribution.to_internal_repr(value)
                            valid = distribution._contains(internal)
                        except (TypeError, ValueError):
                            valid = False
                        if not valid:
                            raise WorkflowError(
                                f"{arm_name} value {name}={value!r} is outside "
                                "the manifest distribution")
                controlled_trials = [control, treatment]
            live_sources = plan_space.get("live_parameter_sources", [])
            if required.get("live_parameter_sources") and not all(
                    item in live_sources for item in required["live_parameter_sources"]):
                raise WorkflowError("Strategy Plan omits required live parameter sources")
            planned_readouts = {
                item.get("name") for item in plan_space.get("preregistered_readouts", [])
                if isinstance(item, dict)}
            required_readouts = {
                item.get("name") for item in required.get("preregistered_readouts", [])}
            if not required_readouts.issubset(planned_readouts):
                raise WorkflowError("Strategy Plan omits required preregistered readouts")
        memory = self._memory()
        if proposal.fingerprint in memory.evaluated_fingerprints():
            raise WorkflowError(f"Fingerprint already evaluated: {proposal.fingerprint}")
        self._assert_new_strategy(proposal, memory)
        experiment = self.root / "experiments" / f"EXP-{round_idx:03d}"
        experiment.mkdir(parents=True, exist_ok=True)
        archived_plan = experiment / "strategy_plan.yaml"
        archived_plan.write_text(yaml.safe_dump(
            {key: value for key, value in plan.items() if key != "source"},
            sort_keys=False, allow_unicode=True), encoding="utf-8")
        archived_plugins = []
        plugin_dir = experiment / "plugins"
        for item in source_payload.get("plugins", []):
            source_plugin = (source_manifest.parent / item).resolve()
            if not source_plugin.is_file():
                raise WorkflowError(f"Strategy plugin not found: {source_plugin}")
            plugin_dir.mkdir(parents=True, exist_ok=True)
            target_plugin = plugin_dir / source_plugin.name
            if source_plugin != target_plugin.resolve():
                shutil.copy2(source_plugin, target_plugin)
            archived_plugins.append(str(Path("plugins") / target_plugin.name))
        source_payload["plugins"] = archived_plugins
        archived = experiment / "challenger_manifest.json"
        archived.write_text(json.dumps(
            source_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        (experiment / "verification_report.json").write_text(json.dumps({
            "status": "passed", "fingerprint": proposal.fingerprint,
            "strategy_plan": str(archived_plan),
            "hypothesis_id": proposal.hypothesis_id,
            "mechanism_key": proposal.mechanism_key,
            "strategy_family": proposal.strategy_family,
            "strategy_mode": proposal.strategy_mode,
            "search_space": proposal.search_space_schema,
            "research_space_expansion": (
                active_expansion["expansion_id"] if active_expansion else None),
            "note": "Schema/registration/ownership validation passed; task training owns the one-batch check.",
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        command, environment = self._command(archived)
        if controlled_trials:
            environment["AUTORESEARCH_ENQUEUED_TRIALS"] = json.dumps(
                controlled_trials, ensure_ascii=False)
        result = run_managed_process(
            command, Path(__file__).resolve().parent.parent,
            experiment / "training.log", int(spec["compute"].get("gpus_per_trial", 0)),
            self.store, f"EXP-{round_idx:03d}", poll_seconds, env=environment,
            timeout_seconds=float(spec["compute"].get(
                "job_timeout_minutes", 0) or 0) * 60 or None)
        if result.returncode != 0:
            state = self.store.load()
            state["failures"] = int(state.get("failures", 0)) + 1
            state["last_error"] = f"Experiment process exited {result.returncode}"
            self.store.save(state)
            stop = evaluate_stop_policy(
                metric_value(state["baseline"]) if state.get("baseline") else None,
                metric_value(state["champion"]) if state.get("champion") else None,
                [item["metric"] for item in state.get("completed_challengers", [])],
                state["failures"], spec["stopping"], spec["metric"]["direction"],
                state.get("gpu_hours", 0.0), spec["compute"].get("max_gpu_hours"))
            phase = "stopped" if stop.stop else "failed"
            return self.store.transition(phase, status=stop.status if stop.stop else "blocked",
                                         last_decision=stop.as_dict())
        return self._record_from_memory(round_idx, poll_seconds)

    def request_diagnosis(self) -> Path:
        """(Re-)emit the Diagnostic Agent request while in the diagnosis phase."""
        state, spec, protocol = self._inputs()
        if state["phase"] != "diagnosis":
            raise WorkflowError(
                f"Diagnostic request can only be emitted from the diagnosis "
                f"phase, not {state['phase']!r}")
        path = write_diagnostic_request(
            self.root, state, spec, protocol, self._memory().data)
        self.store.transition(
            "diagnosis", status="running", last_request=str(path))
        return path

    def submit_diagnosis(self, report: str | Path) -> dict:
        """Validate the Diagnostic Agent analysis and apply the stop decision."""
        state, spec, protocol = self._inputs()
        if state["phase"] != "diagnosis":
            raise WorkflowError(
                f"Diagnostic report cannot be submitted from {state['phase']!r}")
        report, yaml_path, _ = finalize_diagnosis(
            self.root, state, spec, self._memory().data, report)
        decision = report["stop_decision"]
        research_space = self._research_space(state)
        policy = spec["research_space"]
        can_expand = (
            policy["saturation_action"] == "expand"
            and int(research_space.get("expansion_cycles", 0))
            < int(policy["max_expansion_cycles"]))
        active = research_space.get("active_expansion")
        expanded_space_exhausted = bool(
            active and not active.get("remaining_families"))
        trigger_kind = None
        if decision["status"] == "saturated" and can_expand:
            trigger_kind = "deterministic_saturation"
        elif not decision["stop"] and expanded_space_exhausted and can_expand:
            trigger_kind = "approved_expanded_space_exhausted"
        if trigger_kind:
            lifecycle = dict(decision)
            lifecycle["lifecycle_action"] = "expand_research_space"
            lifecycle["trigger_kind"] = trigger_kind
            state["last_report"] = str(yaml_path)
            state["last_decision"] = lifecycle
            research_space["mode"] = "saturation_detected"
            self.store.save(state)
            request = write_expansion_request(
                self.root, state, spec, protocol, self._memory().data,
                yaml_path, trigger_kind=trigger_kind)
            return self.store.transition(
                "research_space_expansion", status="running",
                last_request=str(request), last_report=str(yaml_path),
                last_decision=lifecycle)
        if decision["stop"]:
            return self.store.transition(
                "stopped", status=decision["status"],
                last_report=str(yaml_path), last_decision=decision)
        if expanded_space_exhausted:
            exhausted = dict(decision)
            exhausted.update({
                "stop": True,
                "status": "research_space_exhausted",
                "reason": "approved expanded families exhausted and expansion budget reached",
                "lifecycle_action": "stop",
            })
            return self.store.transition(
                "stopped", status="research_space_exhausted",
                last_report=str(yaml_path), last_decision=exhausted)
        return self.store.transition(
            "awaiting_strategy", status="running",
            last_report=str(yaml_path), last_decision=decision)

    def request_expansion(self) -> Path:
        """Re-emit the current Research-space Expansion Agent request."""
        state, spec, protocol = self._inputs()
        if state["phase"] != "research_space_expansion":
            raise WorkflowError(
                "Expansion request can only be emitted from research_space_expansion")
        trigger = (state.get("last_decision") or {}).get(
            "trigger_kind", "deterministic_saturation")
        path = write_expansion_request(
            self.root, state, spec, protocol, self._memory().data,
            state.get("last_report") or "", trigger_kind=trigger)
        self.store.transition(
            "research_space_expansion", status="running", last_request=str(path))
        return path

    def submit_expansion(self, report: str | Path) -> dict:
        """Validate, freeze, and activate a bounded hypothesis-space expansion."""
        state, spec, _ = self._inputs()
        if state["phase"] != "research_space_expansion":
            raise WorkflowError(
                f"Expansion report cannot be submitted from {state['phase']!r}")
        expected = next_expansion_id(state)
        expansion, yaml_path, _ = finalize_expansion(
            self.root, state, spec, self._memory().data, report)
        research_space = self._research_space(state)
        families = [item["strategy_family"]
                    for item in expansion["proposed_families"]]
        history = list(research_space.get("history", []))
        history.append({
            "expansion_id": expected,
            "report": str(yaml_path),
            "trigger_decision": state.get("last_decision"),
            "approved_families": families,
        })
        research_space.update({
            "mode": "expanded_exploration",
            "expansion_cycles": int(research_space.get("expansion_cycles", 0)) + 1,
            "cycle_start_completed": len(state.get("completed_challengers", [])),
            "history": history,
            "active_expansion": {
                "expansion_id": expected,
                "report": str(yaml_path),
                "approved_families": expansion["proposed_families"],
                "remaining_families": families,
                "consumed_families": [],
                "experiment_requirements": expansion["experiment_requirements"],
            },
        })
        state["last_expansion"] = str(yaml_path)
        self.store.save(state)
        return self.store.transition(
            "awaiting_strategy", status="running",
            last_request=None, last_expansion=str(yaml_path))
