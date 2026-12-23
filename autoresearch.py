"""TaskSpec-driven AutoResearch control-plane CLI.

This command owns grounding, baseline-first enforcement, managed execution,
agent handoffs, diagnosis and deterministic stopping.  ``run_experiment.py``
remains the task-aware training worker.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from engine.workflow import AutoResearchWorkflow
from engine.workflow_state import WorkflowStateStore


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("questions", help="print the Task Grounding questionnaire")
    init = commands.add_parser(
        "init", help="compile TaskSpec, preflight, and emit the Grounding Agent request")
    init.add_argument("--task-spec", required=True)
    for name in ("ground", "baseline", "prepare-strategy", "run-round",
                 "diagnose", "expand", "status"):
        sub = commands.add_parser(name)
        sub.add_argument("--root", required=True)
        if name == "ground":
            sub.add_argument("--report", required=True)
        if name in {"diagnose", "expand"}:
            sub.add_argument("--report")
        if name in {"baseline", "run-round"}:
            sub.add_argument("--poll-seconds", type=float, default=60.0)
        if name == "run-round":
            sub.add_argument("--manifest", required=True)
            sub.add_argument("--strategy-plan", required=True)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.command == "questions":
        from engine.questionnaire import GROUNDING_QUESTIONS
        result = {"questions": GROUNDING_QUESTIONS}
    elif args.command == "init":
        workflow = AutoResearchWorkflow.initialize(args.task_spec)
        result = workflow.store.load()
    else:
        workflow = AutoResearchWorkflow(args.root)
        if args.command == "ground":
            result = workflow.submit_grounding(args.report)
        elif args.command == "baseline":
            result = workflow.run_baseline(args.poll_seconds)
        elif args.command == "prepare-strategy":
            result = {"strategy_request": str(workflow.prepare_strategy())}
        elif args.command == "run-round":
            result = workflow.run_challenger(
                args.manifest, args.strategy_plan, args.poll_seconds)
        elif args.command == "diagnose":
            if args.report:
                result = workflow.submit_diagnosis(args.report)
            else:
                result = {"diagnostic_request": str(workflow.request_diagnosis())}
        elif args.command == "expand":
            if args.report:
                result = workflow.submit_expansion(args.report)
            else:
                result = {"expansion_request": str(workflow.request_expansion())}
        else:
            result = WorkflowStateStore(args.root).load()
            legacy_path = Path(args.root).resolve() / "state.json"
            if result is None and legacy_path.is_file():
                legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
                plateau = legacy.get("plateau") or {}
                result = {
                    "status": "legacy_protocol",
                    "phase": legacy.get("phase"),
                    "legacy_status": legacy.get("status"),
                    "round_idx": legacy.get("round_idx"),
                    "saturation_detected": (
                        plateau.get("mode") == "mechanism_explore"),
                    "completed_without_gain": plateau.get(
                        "completed_without_gain", 0),
                    "workflow_state": None,
                    "migration_required": True,
                    "reason": (
                        "This run predates the frozen Expansion Agent, Strategy "
                        "Plan, and controlled-contrast contracts. It is reported "
                        "read-only and is not silently converted in place."),
                    "recommended_task_spec": (
                        "configs/task_specs/ssdd_vitdet_example.yaml"
                        if "ssdd" in Path(args.root).name.lower() else None),
                }
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return result


if __name__ == "__main__":
    main()
