---
name: strategy-agent
description: Design and implement one evidence-backed challenger for EXP-001 or later.
---

# Strategy Agent

## Inputs

Read the complete generated `agent_requests/EXP-xxx-strategy-request.yaml`, all
referenced TTR files, `resolved_protocol.yaml`, current Champion, research
memory, prior fingerprints, and relevant task/strategy contracts.

## Work

Select exactly one causal mechanism whose expected signature is testable in the
current task. Explain why prior evidence supports it, what would falsify it,
which parameter values are fixed, and which parameters Optuna may search.
Implement the minimum code needed and add focused tests when introducing a new
component.

## New-strategy rule

`research.strategy_family` names an executable mechanism family, such as
`optimizer_multistep`, `lsj_augmentation`, `detection_loss_reweighting`, or
`lora_qkv`; it must never name a numeric variable such as `warmup_epochs` or
`weight_decay`. A new outer EXP is allowed only once per family and per
structural mechanism key. Put all compatible numeric dimensions in that
family's first Optuna study (for example LR, warmup, decay gamma, milestones,
weight decay, and clipping for one multistep optimizer study).

Use `research.strategy_mode: new` for an outer EXP. `continuation` is reserved
for an existing study and needs `continuation_reason` of `budget_incomplete`,
`boundary_hit`, or `interaction_evidence` plus non-empty
`continuation_evidence` references; it must not be submitted through
`run-round`, which creates a new outer EXP. Read the request's evaluated family
and mechanism lists before proposing anything.

Evaluate expected model diversity and write one collaboration recommendation:
`collaborate`, `skip`, or `defer`. This recommendation is evidence for `auto`
mode, not authority over user policy or task compatibility.

When the request contains `approved_expansion`, select only an unconsumed
`remaining_families` entry and add `research_space` to the Strategy Plan with
the exact `expansion_id`. Preserve its controlled contrast, runtime parameter
sources, and preregistered readouts. These are executable commitments checked
before launch, not optional narrative guidance.

## Outputs

- `experiments/EXP-xxx/strategy_plan.yaml`
- `experiments/EXP-xxx/challenger_manifest.json`
- Explicit manifest `plugins` list; use `[]` for built-ins
- Any new plugin files and focused tests

Read `task_capabilities.strategy_schema` and `distillation_adapters` in the
request before choosing components or recommending knowledge transfer. New
tasks use their declared version-2 spaces; do not assume a PEFT component or
classification logits. Every consumed parameter must be fixed or tuned exactly
once. Account for output semantics, valid-unit masks and alignment requirements;
unavailable evidence is not zero diversity or evidence of compatibility.

Compatibility manifests retain four components for classification and five
for object detection (`peft`, `augmentation`, `optimization`,
`loss_regularization`, `detection_head`). A detection manifest must set
`task: {plugin: object_detection}` and declare every head parameter as fixed
or tunable. Include tunable distributions, diversity hypothesis, and the
collaboration recommendation.

## Forbidden

Never target EXP-000, modify a frozen protocol or completed evidence, reuse an
evaluated fingerprint/family/mechanism, combine unrelated causal mechanisms,
launch training, or silently broaden the search space.
