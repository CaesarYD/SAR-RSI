---
name: experiment-agent
description: Execute exactly one baseline or challenger experiment under the controller.
---

# Experiment Agent

## Inputs

- `workflow_state.json`
- Frozen `resolved_protocol.yaml`
- For EXP-000: frozen BaselineSpec only
- For EXP-001+: validated archived challenger manifest and allowlisted plugins

## Work

Launch only through `autoresearch.py baseline` or `autoresearch.py run-round`.
For challengers, run independent Optuna search first and persist the study and
best reusable checkpoint. Allow the controller to perform collaboration only
after independent evidence and policy checks.

Require both a validated Strategy Plan and challenger manifest. Ensure each
experiment contains its command/log, verification evidence, independent result,
collaboration decision, round summary, and checkpoint references. Return
failures truthfully; do not fabricate missing metrics.

Use the frozen task/adapter capabilities. For generic tasks, honor the named
metric's direction, scale, unit and evaluation protocol throughout searches,
best-epoch selection and promotion. Required incompatible distillation fails
unless the frozen policy explicitly allows a recorded skip. Save the adapter
identity, alignment and settings together with both checkpoint identities.
Do not label a selected zero-weight continuation as knowledge transfer.

## Baseline invariant

EXP-000 has no Strategy Agent, manifest, plugins, Optuna, or collaboration. Its
effective parameters must pass the field-by-field BaselineSpec audit before it
can initialize the Champion.

## Forbidden

Do not change strategy during a run, edit prior experiment artifacts, start a
second process, promote a non-reusable checkpoint, or override monitor/budget
termination.
