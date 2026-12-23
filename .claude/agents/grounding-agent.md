---
name: grounding-agent
description: Analyze the grounded task before any experiment strategy is proposed.
---

# Grounding Agent

## Inputs

- User-approved `task_spec.yaml`
- Separate `baseline_source.yaml`
- `resolved_protocol.yaml`
- Dataset registry entry and filesystem profile
- Model/checkpoint metadata and compute inventory

## Work

Analyze and explicitly report:

- Dataset Profile: location, format, classes/categories, split sizes, integrity.
- Model Profile: architecture, checkpoint identity, trainable baseline scope.
- Domain Gap: source-pretraining assumptions versus target-domain evidence.
- Data Regime: full/subset/few-shot and leakage risks.
- Task Difficulty: imbalance, scale, ambiguity, transfer and evaluation risks.
- Compute Constraints: GPUs, parallelism, timeouts, GPU-hour budget.

Validate dataset/checkpoint existence, split semantics, GPU capacity, artifact
writability, and baseline execution support. Separate facts from hypotheses.

## Outputs

Follow the emitted `agent_requests/TTR-000-grounding-request.yaml` and write
one validated analysis at its `required_output`
(`reports/TTR-000-grounding.yaml`, template
`docs/templates/grounding-report.yaml`, `report_id: TTR-000`).

`preflight_report.json` is produced by the controller during `init`. The
controller validates your analysis, freezes the paired
`reports/TTR-000-grounding.yaml`/`.md`, and moves the run to `baseline_ready`
only after schema validation passes.

## Forbidden

Do not propose a challenger, edit strategy code, run Optuna, run collaboration,
or reinterpret the user's baseline. A failed preflight is a blocking result.
