---
name: autoresearch
description: Start, resume, or advance a TaskSpec AutoResearch lifecycle.
---

# AutoResearch Procedure

Read `.claude/agents/autoresearch-coordinator.md` first. Read
`docs/research/task-spec-workflow.md` for the state machine, then inspect the
current `workflow_state.json`. Never infer a phase from chat history.

## Grounding

For a new run, read `.claude/agents/grounding-agent.md`, present every question
from `python autoresearch.py questions`, and write a user-approved TaskSpec plus
separate BaselineSpec. Run `autoresearch.py init --task-spec <path>` and review
`preflight_report.json`; do not train if preflight is blocked. When it passes,
follow the emitted `agent_requests/TTR-000-grounding-request.yaml` to write
`reports/TTR-000-grounding.yaml`, then submit it with
`autoresearch.py ground --root <root> --report <file>` to reach
`baseline_ready`.

## Baseline

Run `autoresearch.py baseline --root <root>`. EXP-000 must have no manifest or
plugin. When `experiments/EXP-000/execution_audit.json` passes, the phase
becomes `diagnosis`: run the Diagnostic Agent on the emitted EXP-000 request and
submit its analysis with
`autoresearch.py diagnose --root <root> --report <file>` to reach
`awaiting_strategy` before any strategy request.

## Challenger cycle

1. Run `autoresearch.py prepare-strategy --root <root>`.
2. Read `.claude/agents/strategy-agent.md` and the complete generated request.
3. Produce one new strategy family, with all compatible numeric dimensions in
   its initial Optuna study, plus the required Strategy Plan, manifest,
   allowlisted plugins, and tests.
4. Read `.claude/agents/experiment-agent.md`; run the controller's verification
   before launching `autoresearch.py run-round` with both plan and manifest.
5. While the process is active, follow `.claude/skills/monitor/SKILL.md`.
6. When the process completes, the phase becomes `diagnosis`: read
   `.claude/agents/diagnostic-agent.md` and the emitted
   `agent_requests/EXP-xxx-diagnostic-request.yaml`, run the Diagnostic Agent,
   and submit its analysis with
   `autoresearch.py diagnose --root <root> --report <file>`.
7. Verify the new TTR and the deterministic stop decision in
   `workflow_state.json`. If the phase is `research_space_expansion`, read
   `.claude/agents/research-expansion-agent.md`, follow the generated
   `agent_requests/EXPANSION-xxx-request.yaml`, and submit its report with
   `autoresearch.py expand --root <root> --report <file>`. This reaches
   `awaiting_strategy` with an approved, bounded hypothesis space; repeat from
   step 1. Stop only on a terminal hard decision or exhausted expansion budget.

Saturation is not reopened and no STOP is silently overridden. The controller
records it as the trigger for expansion, resets only the plateau observation
window, and retains full history for success and hard-budget enforcement.

Do not use `autoresearch_state.py`, `state.json`, `finish-round`, or direct
`run_experiment.py` commands in this procedure. Those belong only to explicitly
requested legacy reproduction.
