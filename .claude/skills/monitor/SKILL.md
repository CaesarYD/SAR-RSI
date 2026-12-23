---
name: monitor
description: Monitor one active TaskSpec-managed experiment without mutating it.
---

# Managed Run Monitoring

This Skill is the sole monitoring contract; there is no separate Monitor Agent.
It is read-only. The Python controller owns timeout termination and state
updates.

Read `<root>/workflow_state.json.active_job`, then inspect only the current
experiment's `training.log` and `monitor_events.jsonl`. Use process/GPU telemetry
only to confirm a suspected stall.

## Cadence and checks

- First check: 60-120 seconds.
- Stable direct training: 120-270 seconds.
- Optuna search: 300-600 seconds.
- Near completion or suspected issue: 60-180 seconds.

At each check report the experiment ID, phase, PID state, latest epoch/trial,
finite loss/metric status, log growth, and any traceback, OOM, NaN/Inf, timeout,
or repeated no-progress evidence. A plateau alone is not a hung process.

When the process exits, verify exit code and the evidence required by
`docs/research/artifacts-and-records.md`. Report discrepancies to the
Coordinator; never repair or manufacture evidence.

Never edit state, logs, manifests, studies, reports, or checkpoints. Never
start, restart, terminate, tune, promote, diagnose, or advance a round.
