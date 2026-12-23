---
name: optuna
description: Design or diagnose Optuna search without bypassing the TaskSpec controller.
---

# Optuna Procedure

For EXP-001+, the Experiment Agent and `autoresearch.py run-round` own the
study. Do not launch a second standalone study, alter its storage, or change
manifest ranges after the experiment begins. EXP-000 never uses Optuna.

Before a managed search, verify that every tunable parameter is consumed by its
registered component, fixed and tunable ownership do not overlap, component
keys do not collide, distributions are bounded and type-correct, and the study
direction matches the TaskSpec metric. The manifest and implementation IDs own
study identity.

One outer strategy family owns one initial study. Put compatible numeric
dimensions in that study; changing LR, warmup, weight decay, clipping, or
other values inside the same mechanism never creates another outer strategy.
Only incomplete budget, a boundary optimum, or evidence of an untested
interaction can justify a documented continuation of that original study.

After search, inspect completed/pruned/failed counts, best reusable checkpoint,
top-trial stability, boundary hits, repeated failures, and whether the best
trial supports or falsifies the Strategy Plan. Keep these observations as
evidence for the Diagnostic Agent; the deterministic controller owns promotion
and stopping.

Standalone `--mode optuna` is allowed only when the user explicitly requests an
investigation outside AutoResearch. It does not advance `workflow_state.json`
and must use a separate artifact root and study name.
