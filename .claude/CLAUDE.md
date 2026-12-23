# SAR ViT AutoResearch

## Authority hierarchy

For new research runs, resolve disagreements in this order:

1. User-approved `task_spec.yaml` and `baseline_source.yaml` define intent and
   EXP-000.
2. Frozen `resolved_protocol.yaml` plus `workflow_state.json` define executable
   values and current state.
3. The Python controller enforces phase, evidence, compatibility, budget, and
   stopping gates.
4. `.claude/agents/*.md` define reasoning-role contracts.
5. `.claude/skills/*/SKILL.md` define operational procedures for those roles.
6. `docs/` explains architecture and task-specific facts; it does not override
   a frozen run.

Legacy `autoresearch_state.py`, `state.json`, and `round_<NNN>` workflows are
compatibility surfaces only. Never use them to start or advance a new TaskSpec
run unless the user explicitly requests legacy reproduction.

## Global invariants

- Start every new run through `autoresearch.py`; `run_experiment.py` is its
  task-aware worker.
- EXP-000 is the separately editable, frozen manual BaselineSpec. It has no
  Strategy Agent, manifest, generated plugins, Optuna, or collaboration.
- EXP-001+ requires exactly one evidence-backed causal hypothesis, a unique
  executable fingerprint, a Strategy Plan, and a validated manifest.
- Run at most one managed training process at a time. Completed experiments,
  Champion checkpoints, source configs, reports, and contract hashes are
  immutable.
- Evaluate a challenger independently before collaboration. User policy,
  Strategy Agent recommendation, measured diversity, task compatibility, and
  collaboration budget jointly determine entry.
- Promote only a strictly better reusable single-model checkpoint under the
  metric direction and configured margin.
- Only the deterministic TaskSpec stop policy may assign a terminal result.
  Failed attempts never count as completed challenger rounds.
- When `test.final_only: true`, Optuna, admission, promotion, and diagnosis must
  use the declared validation split, never the final test set.

## Role and Skill routing

Load `.claude/skills/autoresearch/SKILL.md` for a full lifecycle. That Skill
loads the Coordinator contract and the phase-specific Grounding, Strategy,
Experiment, or Diagnostic Agent contract. During a live managed job, load only
the Monitor Skill; it is read-only. Use the Optuna Skill only for standalone
study design or diagnosis—the Experiment Agent owns Optuna inside a managed
round.

## Canonical locations

| Purpose | Location |
|---|---|
| User intent examples | `configs/task_specs/` |
| Manual baseline examples | `configs/baselines/` |
| Dataset registry | `configs/datasets/catalog.yaml` |
| Current run state | `<root>/workflow_state.json` |
| Frozen inputs | `<root>/{task_spec,baseline_source,resolved_protocol}.yaml` |
| Grounding/diagnostic history | `<root>/reports/TTR-*.{yaml,md}` |
| Strategy handoffs | `<root>/agent_requests/` |
| Experiment evidence | `<root>/experiments/EXP-*` |
| Agent contracts | `.claude/agents/` |
| Operational Skills | `.claude/skills/` |
| Normative lifecycle | `docs/research/task-spec-workflow.md` |
| Artifact schema | `docs/research/artifacts-and-records.md` |
| Strategy/task contracts | `docs/architecture/` |

Changing dataset, split, model, checkpoint, baseline, metric, stopping policy,
collaboration policy, compute limits, or an Agent/Skill contract requires a new
protocol hash and therefore a new artifact root.
