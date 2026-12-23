# MSTAR SOC / HiViT Task Contract

This document contains task-specific facts and compatibility constraints. For a
run, the frozen TaskSpec, BaselineSpec, and resolved protocol are authoritative.

## Data and evaluation

- Registry ID: `MSTAR_SOC`; format: class folders under `TRAIN` and `TEST`.
- The bundled protocol uses five deterministic training samples per class with
  seed 2.
- The recommended TaskSpec uses a TRAIN-only 20% holdout for Optuna, promotion,
  collaboration admission, and diagnosis, with TEST declared final-only.
- Changing validation source, shot count, split fraction, or seed policy creates
  a new protocol and artifact root.

EOC variants require separately registered datasets with their own TRAIN/TEST
directories. Do not infer their presence from the SOC registry entry.

## Model and baseline

The bundled manual BaselineSpec is
`configs/baselines/mstar_hivit_last6.yaml`: HiViT-B initialized from the
checkpoint-800 asset, final six attention blocks plus `fc_norm` and classifier,
30 epochs, batch size 25, AdamW LR `1e-3`, FP32, and the declared SAR transform.
The execution audit—not this page—determines the effective EXP-000 values.

The checkpoint is epoch 800 while the paper's final table describes a different
pretraining schedule. Report this as the checkpoint-800 protocol, not an exact
paper reproduction.

## Strategy constraints

- HiViT methods must declare `supported_model_families = ("hivit",)` and use
  `models.registry.describe_model_capabilities`.
- Do not assume all blocks contain attention or have one dimension; HiViT has
  PatchMerge and MLP-only blocks and uses `fc_norm`.
- Treat normalization, AMP, augmentation, split policy, and trainable scope as
  explicit interventions. Never let them silently change EXP-000.
- Numeric variants stay inside one manifest-owned Optuna study; structural
  changes require a new EXP fingerprint.

## Start

```powershell
python .\autoresearch.py init --task-spec .\configs\task_specs\mstar_hivit_example.yaml
python .\autoresearch.py baseline --root .\auto_research\mstar_hivit_workflow_v1
```

Use the TaskSpec workflow for all later phases. Direct `main_tune.py` commands
are implementation/debugging tools and do not advance a managed run.
