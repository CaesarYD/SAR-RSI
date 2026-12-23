# SAR-RSI

SAR image interpretation with a TaskSpec-driven research workflow.

Workflow: TaskSpec init -> preflight -> grounding -> EXP-000 -> diagnosis ->
strategy -> independent search -> optional distillation -> diagnosis -> deterministic stop.
Default task seeds: MSTAR 5, SAR-ACD 2, FUSAR-Ship 2; other profiles retain their declared seed.
Optuna uses deterministic trial seeds for reproducible parameter search.

## Start

Use the existing tuning Python environment. Data and pretrained assets are external.
Update dataset locations and checkpoint paths in configs before initialization.

```bash
python autoresearch.py init --task-spec configs/task_specs/sar_acd_p30_example.yaml
```

Ask the research agent to follow .claude/skills/autoresearch/SKILL.md, inspect the
generated grounding request, submit the actual report, run the baseline and
continue the strategy/diagnosis cycle until the configured stopping decision.
SAR-ACD: 30% TRAIN, complementary holdout, ViT-B, checkpoint-80, 100 epochs,
batch 100, initial seed 2. Required KD: six alpha/T trials per challenger round,
30 epochs per trial; EXP-000 is the non-distilled baseline.

This directory ships no run history, generated strategy plugins, weights, data,
Optuna databases, IDE settings, account settings, caches or version-control history.
Python identifiers/configuration keys use sar_rsi; human-facing branding uses SAR-RSI.
Each run freezes its TaskSpec, implementation contracts and model settings.
