# TaskSpec Artifact Contract

This document defines the current artifact schema. It does not define lifecycle
or stopping; those belong to `task-spec-workflow.md` and the frozen TaskSpec.

## Run-root authority

| Artifact | Purpose |
|---|---|
| `workflow_state.json` | authoritative phase, status, active job, budgets, Champion |
| `events.jsonl` | append-only state-transition and job events |
| `task_spec.yaml` | frozen user intent copied at initialization |
| `baseline_source.yaml` | frozen user-owned EXP-000 values |
| `resolved_protocol.yaml` | include-free executable protocol, hashes, contract snapshot |
| `preflight_report.json` | dataset/checkpoint/GPU/split/contract checks |
| `research_memory.json` | Champion, fingerprints, metrics, promotion history |
| `reports/TTR-*.yaml` | structured Grounding/Diagnostic history |
| `reports/TTR-*.md` | human-readable rendering of the same report |
| `agent_requests/TTR-000-grounding-request.yaml` | immutable Grounding handoff |
| `agent_requests/EXP-*-diagnostic-request.yaml` | immutable Diagnostic handoff |
| `agent_requests/EXP-*-strategy-request.yaml` | immutable Strategy handoff |

`results.tsv` is an auxiliary worker/Optuna index. It never controls phase,
promotion, collaboration, or stopping.

## Experiment layout

Every current experiment lives under `experiments/EXP-NNN/`.

EXP-000 must contain baseline training evidence, `round_summary.json`,
`analysis.md`, and `execution_audit.json`. Its audit must state that Optuna,
Strategy Agent, generated plugins, and collaboration were absent.

EXP-001+ must retain:

- `strategy_plan.yaml` and `challenger_manifest.json`;
- immutable copies of explicitly allowlisted plugin sources;
- `verification_report.json` with fingerprint and Strategy Plan reference;
- `training.log` and `monitor_events.jsonl`;
- independent Optuna/fixed-candidate evidence and reusable checkpoint path;
- `collaboration/decision.yaml`, including rejection reasons when skipped;
- collaboration search/checkpoint evidence when admitted;
- `round_summary.json` and `analysis.md`.

Failed attempts retain their plan, manifest, fingerprint, phase, error, and log.
They increment the failure budget but never the completed-challenger count.

Every completed experiment keeps the agent-submitted
`diagnostic_report.yaml` that the controller validated when composing its TTR.

## Immutability

Never rewrite a completed EXP directory, TTR, source config, contract snapshot,
or Champion checkpoint. A refinement is a new EXP with a new fingerprint.
Runtime-only heartbeats and the current state are mutable while their owning job
is active; completed evidence is append-only or immutable.

## Legacy boundary

`state.json`, `runs/<run_id>/`, `round_<NNN>/`, and manual `finish-round` belong
to the pre-TaskSpec compatibility workflow. They may remain as historical
evidence but are never consulted to advance a new run.
