# TaskSpec AutoResearch Workflow

## Authority and identifiers

New runs have one authoritative control file, `workflow_state.json`, and four
classes of immutable inputs/evidence:

1. `task_spec.yaml`: user intent, split policy, stopping policy, collaboration
   policy and compute limits.
2. `baseline_source.yaml`: the user-owned manual baseline copied at kickoff.
3. `resolved_protocol.yaml`: a fully resolved worker profile.
4. `reports/TTR-*.{yaml,md}` and `experiments/EXP-*`: analysis and execution
   evidence.

`TTR-000` is the pre-training grounding report. `EXP-000` is always the manual
baseline. Challenger experiments start at `EXP-001`.

## Lifecycle

```text
grounding -> preflight -> grounding_analysis -> baseline_ready
-> baseline_running -> diagnosis -> awaiting_strategy
-> strategy_ready -> strategy_verification -> independent_search
-> collaboration_decision -> collaboration? -> diagnosis
-> awaiting_strategy | research_space_expansion | stopped
research_space_expansion -> awaiting_strategy
```

Run `python autoresearch.py questions` to obtain the machine-readable grounding
questionnaire. After completing a TaskSpec, `autoresearch.py init` resolves the
dataset through `configs/datasets/catalog.yaml`, validates files/checkpoints,
checks GPU capacity and test-leakage declarations, writes `preflight_report.json`,
emits the TTR-000 grounding request, and freezes the task, baseline,
Agent/Skill contract and protocol hashes. The Grounding Agent's analysis is
submitted with `autoresearch.py ground --report`; only then does the run
become `baseline_ready`.

## Baseline-first invariant

The controller refuses a strategy request while `state.baseline` is empty.
During EXP-000 it sets an empty plugin allowlist and launches the worker without
a challenger manifest. The completed round is compared field-by-field with the
resolved BaselineSpec and written to `experiments/EXP-000/execution_audit.json`.
Only a passing audit initializes the Champion and unlocks EXP-001.

## Agent contracts

Grounding and Diagnostic Agents write analysis reports that the controller
validates; the controller then freezes the paired structured YAML and readable
Markdown TTR records. `init` and every completed experiment end in a standing
phase (`grounding_analysis`, `diagnosis`) with a request packet under
`agent_requests/`; the run advances only when the agent's analysis is submitted
through `autoresearch.py ground --report` or
`autoresearch.py diagnose --report`. For diagnosis the controller then applies
the deterministic lifecycle decision and moves to `awaiting_strategy`,
`research_space_expansion`, or `stopped`. Expansion reports are submitted with
`autoresearch.py expand --report` and frozen under `research_expansions/`.

The Strategy Agent receives an
`agent_requests/EXP-xxx-strategy-request.yaml` packet listing every technical
report, the current Champion, evaluated fingerprints, collaboration policy and
required outputs.

Reasoning-role contracts live under `.claude/agents/`: Coordinator, Grounding,
Strategy, Experiment, Diagnostic, and Research-space Expansion. The AutoResearch Skill loads the role
needed by the current phase. Monitoring is deliberately a read-only Skill, not
a duplicate Agent. Collaboration has no separate Agent: its decision combines
the user policy, Strategy recommendation and measured evidence under Python
compatibility/budget gates.

Agent/Skill repository-relative paths and SHA-256 hashes are part of the frozen
protocol. Generated reports and request packets carry that snapshot so a run
cannot silently change behavior when a contract is edited.

New manifests must include an explicit `plugins` list. Use `[]` for built-in
components. Relative plugin files are archived under the current experiment;
the worker imports only this allowlist. Legacy one-round runs without the key
retain package discovery for compatibility.

Every challenger also requires a `strategy_plan.yaml`. `run-round` cross-checks
its experiment ID, hypothesis, causal mechanism, expected signature, falsifier,
diversity hypothesis and collaboration recommendation against the manifest
before launching a worker.

`research.strategy_family` is a controller-enforced executable mechanism
family. One family and one structural mechanism may create only one outer EXP;
the initial study must include all compatible numeric dimensions. Reusing a
family or mechanism through `run-round` is rejected, so LR/warmup/gamma and
similar numeric sweeps cannot be misrepresented as separate strategies.

## Monitoring and budgets

The controller launches one worker process at a time. For multi-GPU trials it
uses `torch.distributed.run` with `gpus_per_trial`. It records the PID and
command, tails logs read-only, writes heartbeats/anomalies to
`monitor_events.jsonl`, enforces the job timeout, and accounts wall-clock GPU
hours. New launches are rejected after the round, failure or GPU-hour budget is
exhausted.

## Collaboration and stopping

`collaboration.mode` is `always`, `never`, or `auto`. Task/model compatibility
is always a hard gate. Auto mode combines the Strategy Agent recommendation
with measured accuracy gap, representation divergence and complementarity. The
decision is saved to `experiments/EXP-xxx/collaboration/decision.yaml`.
`max_collaboration_rounds` is a hard outer-loop budget even when the mode is
`always`; `search_trials` and `training_epochs` bound work inside an admitted
collaboration round. `adapter` pins the task-owned transfer contract and
`weight` pins the fixed knowledge-loss coefficient when `search_trials: 0`.
Compilation fails before launch if collaboration is enabled without a
registered adapter, or if `always` has no positive training budget.

Metric values carry an explicit direction and scale. Success requires both the
minimum valid challenger count and the configured directed gain over EXP-000.
Saturation is allowed only after that minimum. By default it stops. When
`research_space.saturation_action: expand`, and an expansion-cycle budget
remains, it instead creates an auditable Expansion Agent handoff. The approved
report constrains the next Strategy Plan to new families, a controlled contrast,
live runtime parameter sources, and preregistered readouts as configured.

Expansion resets only the plateau epoch. Target gain and maximum rounds,
failures, and GPU-hours continue to use the full run history and remain hard
terminal decisions. This makes later rounds semantically explicit expanded
hypothesis exploration rather than repeated `STOP -> override -> reopen`.

## Legacy-run boundary

Runs containing only `state.json` predate the frozen Agent contracts, Strategy
Plan validation, and controlled-trial handoff. `autoresearch.py status --root`
identifies them as `legacy_protocol` and reports saturation read-only. They are
not converted in place: adding the new lifecycle after observing their results
would silently change the protocol and could mislabel later rounds. Start a
fresh TaskSpec root to use research-space expansion; retain the legacy root as
prior evidence rather than rewriting it.
